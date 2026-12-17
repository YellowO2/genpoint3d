# the backbone
import torch
from pi4 import Pi4
from pi4.models.decoder import MotionDecoder
from pi4.models.heads.tracking import TrackingHead, TrackingRefinement, Tracker, convex_upsample, coordinate_grid, warp
from pi4.models.layers import Block, feature_pyramid, patch_positions
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

GEOMETRY = ("encoder", "geometry_decoder", "point_head", "camera_head", "metric_head", "depth_refiner")
MEAN = (0.485, 0.456, 0.406)
DEVIATION = (0.229, 0.224, 0.225)


def checkpointed(function, *inputs, **options):
    return checkpoint(function, *inputs, use_reentrant=False, **options)


class CheckpointedBlock(Block):
    def forward(self, *inputs, **options):
        return checkpointed(super().forward, *inputs, **options)


def convex_features(features, weights):
    batch_size, channels, height, width = features.shape
    mask = weights.reshape(batch_size, 9, 4, height * width).softmax(dim=1).to(features.dtype)
    neighbours = F.unfold(features, 3, padding=1).reshape(batch_size, channels, 9, height * width)
    up = torch.einsum("bckn,bksn->bcsn", neighbours, mask)
    return (up.reshape(batch_size, channels, 2, 2, height, width).permute(0, 1, 4, 2, 5, 3)
            .reshape(batch_size, channels, 2 * height, 2 * width))


class TrainMotionDecoder(MotionDecoder):
    def __init__(self):
        super().__init__()
        self.readout = CheckpointedBlock(1024, 16, normalize=True, scaled=True)

    def step(self, features, geometry, positions, batch_size, frames, index):
        frame_geometry = geometry.reshape(batch_size * frames, -1, 1024)
        features = self.frame_block(features.reshape_as(frame_geometry), positions,
                                    gates=self.frame_gates(index, batch_size * frames),
                                    modulation=self.frame_condition(frame_geometry, index))
        global_geometry = geometry.reshape(batch_size, -1, 1024)
        return self.global_block(features.reshape_as(global_geometry), gates=self.global_gates(index, batch_size),
                                 modulation=self.global_condition(global_geometry, index))

    def forward(self, initial, geometry, positions, batch_size, frames):
        features = initial
        for index in range(8):
            features = checkpointed(self.step, features, geometry, positions, batch_size, frames, index)
        return self.readout(features.reshape(batch_size * frames, -1, 1024), positions).float()


def checkpointed_refinement():
    refinement = TrackingRefinement()
    refinement.blks = nn.ModuleList(CheckpointedBlock(384, 6) for _ in range(12))
    for temporal in refinement.temporal_blocks:
        temporal.self_attn_block = CheckpointedBlock(384, 6, epsilon=1e-5)
    return refinement


class TrainTrackingHead(TrackingHead):
    def __init__(self):
        super().__init__()
        self.refine_net = checkpointed_refinement()

    def step(self, features, reference, hidden, flow, batch_size, frames):
        height, width = features.shape[-2:]
        sampled = warp(features, coordinate_grid(1, height, width, features.device) + flow).to(features.dtype)
        inputs = self.warp_linear(torch.cat((reference, sampled, hidden, flow.to(features.dtype)), dim=1))
        pyramid = self.refine_net.encode(inputs.reshape(batch_size, frames, 64, height, width))
        refined = torch.cat([checkpointed(self.refine_net.decode, [level[start:start + 8] for level in pyramid], height, width)
                             for start in range(0, batch_size * frames, 8)])
        hidden = self.refine_transform(torch.cat((refined, hidden), dim=1))
        with torch.autocast("cuda", enabled=False):
            update = self.flow_head(hidden.float())
        return hidden, flow + update[:, :2], update

    def forward(self, features):
        batch_size, frames, _, height, width = features.shape
        reference = features[:, :1].expand_as(features).flatten(0, 1)
        features = features.flatten(0, 1)
        hidden = self.hidden_conv(torch.cat((reference, features), dim=1))
        flow = features.new_zeros(batch_size * frames, 2, height, width, dtype=torch.float32)
        for _ in range(5):
            hidden, flow, update = checkpointed(self.step, features, reference, hidden, flow, batch_size, frames)
        with torch.autocast("cuda", enabled=False):
            weights = 0.25 * self.upsample_weight(hidden.float())
            up_flow, information = convex_upsample(flow, update[:, 2:], weights)
            hidden = torch.cat([checkpointed(convex_features, *chunks) for chunks in zip(hidden.split(4), weights.split(4))])
        up_flow = up_flow.reshape(batch_size, frames, 2, height * 2, width * 2)
        up_flow = up_flow - up_flow[:, :1] + coordinate_grid(1, height * 2, width * 2, features.device)[None]
        information = information.reshape(batch_size, frames, 2, height * 2, width * 2)
        hidden = hidden.reshape(batch_size, frames, 64, height * 2, width * 2)
        return up_flow.permute(0, 1, 3, 4, 2), information[:, :, 0], information[:, :, 1], hidden.permute(0, 1, 3, 4, 2)


class TrainTracker(Tracker):
    def __init__(self):
        super().__init__()
        self.head = TrainTrackingHead()

    def frame_features(self, tokens, images):
        height, width = images.shape[-2:]
        motion = self.motion_features(feature_pyramid(self.proj(tokens.float()), height, width, 4))[0]
        mean = images.new_tensor(MEAN)[None, :, None, None]
        deviation = images.new_tensor(DEVIATION)[None, :, None, None]
        rgb = self.rgb_encoder((images * deviation + mean).clamp(0, 1))
        return self.head.fmap_conv(torch.cat((motion.to(rgb.dtype), rgb), dim=1))

    def forward(self, tokens, images, query_frames):
        batch_size, frames, _, height, width = images.shape
        features = torch.cat([checkpointed(self.frame_features, frame_tokens, frame_images)
                              for frame_tokens, frame_images in zip(tokens.split(1), images.flatten(0, 1).split(1))])
        features = features.reshape(batch_size, frames, 64, height // 2, width // 2)
        order = (torch.arange(frames, device=images.device) + query_frames[:, None]) % frames
        rows = torch.arange(batch_size, device=images.device)[:, None]
        restore = order.argsort(dim=1)
        return tuple(output[rows, restore] for output in self.head(features[rows, order]))


class Pi4Train(Pi4):
    def __init__(self):
        super().__init__()
        self.motion_decoder = TrainMotionDecoder()
        self.tracker = TrainTracker()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        model = super().from_pretrained(*args, **kwargs)
        for name in GEOMETRY:
            getattr(model, name).requires_grad_(False)
        return model

    def frame_points(self, tokens, height, width):
        rays, log_depth, confidence, feature = self.point_head(tokens, height, width)
        return self.depth_refiner(rays, log_depth.exp().clamp_min(1e-6).log(), feature), confidence

    @torch.no_grad()
    def geometry(self, normalized, positions):
        batch_size, frames, _, height, width = normalized.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            geometry, initial = self.geometry_decoder(self.encoder(normalized.flatten(0, 1)), positions, batch_size, frames)
        with torch.autocast("cuda", enabled=False):
            points, confidences = zip(*(self.frame_points(tokens, height, width) for tokens in geometry[:, 5:].split(1)))
            prediction = dict(
                local_points=torch.cat(points).reshape(batch_size, frames, height, width, 3),
                camera_poses=self.camera_head(geometry, positions).reshape(batch_size, frames, 4, 4),
                metric_scale=self.metric_head(geometry[:, 5:], positions[:, 5:], batch_size),
                confidence=torch.cat(confidences).reshape(batch_size, frames, height, width).sigmoid(),
            )
        return prediction, geometry, initial

    def forward(self, images, query_frame):
        batch_size, frames, _, height, width = images.shape
        queries = torch.as_tensor(query_frame, device=images.device).expand(batch_size)
        images = images.float()
        normalized = (images - images.new_tensor(MEAN).reshape(1, 1, 3, 1, 1)) / images.new_tensor(DEVIATION).reshape(1, 1, 3, 1, 1)
        positions = patch_positions(batch_size * frames, height // 16, width // 16, images.device)
        prediction, geometry, initial = self.geometry(normalized, positions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            motion = self.motion_decoder(initial, geometry, positions, batch_size, frames)[:, 5:]
            tracks, visibility, confidence, features = self.tracker(motion, normalized, queries)
            mask = torch.cat([checkpointed(self.motion_mask, frame_motion, frame_image)
                              for frame_motion, frame_image in zip(motion.split(1), normalized.flatten(0, 1).split(1))])
        prediction.update(
            tracks_2d=tracks,
            visibility=visibility.sigmoid(),
            tracking_confidence=confidence.sigmoid(),
            dynamic_mask=mask.reshape(batch_size, frames, height, width).sigmoid(),
            track_features=features,
            query_frame=queries,
            tracks_3d=self.lift_tracks(tracks, prediction["local_points"], prediction["camera_poses"], prediction["metric_scale"]),
        )
        return prediction

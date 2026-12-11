set -uo pipefail
cd $HOME/scratch/a4d_src/4danything
T=$(cat $HOME/.cache/huggingface/token)
fetch() {
  local repo=$1 file=$2 out=$3
  mkdir -p "$(dirname "$out")"
  for try in 1 2 3 4 5; do
    curl -sfL -C - --retry 5 -H "Authorization: Bearer $T" -o "$out" "https://huggingface.co/$repo/resolve/main/$file" && return 0
    sleep 20
  done
  echo "FAILED $repo $file"; return 1
}
for f in ss.pt slat.pt decoder.pt; do fetch ncc2/4DAnything $f checkpoints/4danything/$f; done
(cd checkpoints/4danything && sha256sum -c <<'SHA'
42082083dc68dbc652914a9e5e2bece8b2bf3c59416dcfacfba2e3b3f0a62976  ss.pt
7ecf6b784d27e001401900d4a5e1daadcf659261c8630f3f1cd05729b40a59be  slat.pt
4b592c07da6318423d9e7d8a23fb19435f82a8eb937eb17261f340679e851ea7  decoder.pt
SHA
)
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w "%{http_code}" -L -I -H "Authorization: Bearer $T" "https://huggingface.co/facebook/sam-3d-objects/resolve/main/checkpoints/pipeline.yaml")
  echo "$(date) sam-3d-objects access: $code"
  [ "$code" = 200 ] && break
  sleep 300
done
[ "$code" = 200 ] || { echo "SAM3D STILL GATED"; exit 1; }
for f in pipeline.yaml slat_decoder_gs.ckpt slat_decoder_gs.yaml slat_decoder_gs_4.ckpt slat_decoder_gs_4.yaml slat_decoder_mesh.ckpt slat_decoder_mesh.pt slat_decoder_mesh.yaml slat_encoder.ckpt slat_encoder.yaml slat_generator.ckpt slat_generator.yaml ss_decoder.ckpt ss_decoder.yaml ss_encoder.ckpt ss_encoder.yaml ss_generator.ckpt ss_generator.yaml; do
  fetch facebook/sam-3d-objects checkpoints/$f checkpoints/sam3d/$f || exit 1
done
touch checkpoints/sam3d/ss_encoder.safetensors
mkdir -p checkpoints/sam3d_objscale
for f in checkpoints/sam3d/*; do ln -f "$f" checkpoints/sam3d_objscale/; done
rm checkpoints/sam3d_objscale/pipeline.yaml
sed 's/use_scene_scale: true/use_scene_scale: false/' checkpoints/sam3d/pipeline.yaml > checkpoints/sam3d_objscale/pipeline.yaml
grep -q "use_scene_scale: false" checkpoints/sam3d_objscale/pipeline.yaml
ls -la checkpoints/*/ && echo "WEIGHTS OK"

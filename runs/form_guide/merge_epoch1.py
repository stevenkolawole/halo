"""Merge glimmer_fix's end-of-epoch-1 adapter into /shared/models/glimmer_fix_epoch1, so the first trained Glimmer score lands about 80 minutes
before the 2-epoch run ends (10 Dec). Waits for the first complete checkpoint at or after step 280 of 570 (epoch 0.98; save_total_limit 2 deletes it
by step 320), copies it out of the run, then merges it with Halo's script as glimmer_arm.finish() does. Runs on CPU."""
import shutil, subprocess, sys, os, time
from pathlib import Path
SHARED, WORK = Path("/shared"), Path("/work")
RUN, KEEP, TARGET = SHARED / "training" / "glimmer_fix", SHARED / "training" / "glimmer_fix_e1", SHARED / "models" / "glimmer_fix_epoch1"
SNAPSHOT = Path("/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7")
STEP = 280
end = time.time() + 4 * 3600
while not KEEP.exists():
    done = sorted(int(p.parent.name.split("-")[1]) for p in RUN.glob("checkpoint-*/trainer_state.json"))
    ready = [s for s in done if s >= STEP]
    if ready:
        time.sleep(30)  # let the save finish its last files
        shutil.copytree(RUN / f"checkpoint-{ready[0]}", KEEP.with_name(KEEP.name + ".part"), ignore=shutil.ignore_patterns("optimizer*", "global_step*", "rng_state*"))
        KEEP.with_name(KEEP.name + ".part").rename(KEEP)
        print(f"KEPT checkpoint-{ready[0]}", flush=True)
        break
    if time.time() > end:
        sys.exit("RULE no checkpoint at or after step %d within 4 hours" % STEP)
    time.sleep(60)
part = TARGET.with_name(TARGET.name + ".part")
shutil.rmtree(part, ignore_errors=True)
halo = WORK / "halo" if (WORK / "halo").exists() else Path(os.environ.get("HALO", "/work/halo"))
subprocess.run([sys.executable, "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(KEEP), "--output_dir", str(part), "--streaming"],
               cwd=halo, env=os.environ | {"PYTHONPATH": str(halo), "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}, check=True)
for name in ("chat_template.jinja", "processor_config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
    if not (part / name).exists() and (SNAPSHOT / name).exists():
        shutil.copy(SNAPSHOT / name, part / name)
size = sum(p.stat().st_size for p in part.iterdir()) / 2**30
if size < 50:
    sys.exit(f"RULE merged model is {size:.1f} GiB, not about 56")
shutil.rmtree(TARGET, ignore_errors=True); part.rename(TARGET)
print(f"DONE glimmer_fix_epoch1 {size:.1f} GiB in {TARGET}", flush=True)

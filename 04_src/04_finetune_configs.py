"""Write the fine-tuning jobs for finetune-hf-vits (run them in Colab, notebook Part B).

Run: python 04_src/04_finetune_configs.py
For each model (main model at 14, 35 and 140 school sentences, matched comparator at 140 Ezra sentences)
and each of the 5 training seeds, this writes:
  02_data/processed/ft_<model>/train/metadata.csv and validation/metadata.csv  (audiofolder layout, real mode)
  03_configs/finetune/<model>_seed<seed>.json                                  (finetune-hf-vits settings)
Identical settings for every job: same base, learning rate, step cap, checkpoint rule and seeds.
Only the training sentences differ (the matched comparator rule). Both models select checkpoints on the
same 20 school validation sentences. The 40 test sentences are never used here.
Never push private recordings to any hub: push_to_hub is always false.
"""
import json

from common import ROOT, done, is_demo, load_config, path, read_csv, write_csv

JOBS = {
    "MAIN_school140": lambda r: r["side"] == "school" and r["split"] == "train",
    "MAIN_school35": lambda r: r["side"] == "school" and r["split"] == "train" and r["in35"] == "1",
    "MAIN_school14": lambda r: r["side"] == "school" and r["split"] == "train" and r["in14"] == "1",
    "L5_matched": lambda r: r["side"] == "bible" and r["split"] == "train",
}


def main():
    cfg = load_config()
    ft = cfg["finetune"]
    rows = read_csv(path(cfg, "sentences"))
    val = [r for r in rows if r["side"] == "school" and r["split"] == "val"]
    out_cfg = ROOT / "03_configs" / "finetune"
    out_cfg.mkdir(parents=True, exist_ok=True)
    n = 0
    for model, sel in JOBS.items():
        train = [r for r in rows if sel(r)]
        assert not any(r["split"] == "test" for r in train + val), "Test sentences must never enter fine-tuning"
        data_dir = ROOT / "02_data" / "processed" / f"ft_{model}"
        for split, items in (("train", train), ("validation", val)):
            write_csv(data_dir / split / "metadata.csv",
                      [{"file_name": f"{r['sentence_id']}.wav", "text": r["text_full"]} for r in items])
        for seed in ft["seeds"]:
            job = {
                "project_name": f"group14_{model}", "push_to_hub": False, "report_to": [], "overwrite_output_dir": True,
                "output_dir": f"./models/{model}_seed{seed}",
                "dataset_name": str(data_dir), "audio_column_name": "audio", "text_column_name": "text",
                "train_split_name": "train", "eval_split_name": "validation",
                "max_duration_in_seconds": cfg["sentence_set"]["max_speech_sec"],
                "min_duration_in_seconds": cfg["sentence_set"]["min_speech_sec"],
                "max_tokens_length": 500,
                "model_name_or_path": "./mms-tts-aka-with-discriminator",   # made once by convert_original_discriminator_checkpoint.py
                "do_train": True, "max_steps": ft["max_steps"], "per_device_train_batch_size": 8,
                "learning_rate": ft["learning_rate"], "adam_beta1": 0.8, "adam_beta2": 0.99, "warmup_ratio": 0.01,
                "do_eval": True, "eval_steps": 100, "save_steps": 100, "per_device_eval_batch_size": 8,
                "weight_disc": 3, "weight_fmaps": 1, "weight_gen": 1, "weight_kl": 1.5, "weight_duration": 1, "weight_mel": 35,
                "fp16": True, "seed": seed,
            }
            (out_cfg / f"{model}_seed{seed}.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
            n += 1
        print(f"  {model}: {len(train)} training sentences, {len(val)} validation sentences")
    note = " (demo: configs only, no audio)" if is_demo(cfg) else ""
    done(f"{n} fine-tuning jobs written to 03_configs/finetune{note}",
         "Run them in Colab (notebook Part B), then python 04_src/03_synthesise.py on the Pi")


if __name__ == "__main__":
    main()

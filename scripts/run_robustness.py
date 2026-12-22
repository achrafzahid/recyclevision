"""Run a prompt-robustness sweep; each run uses identical image IDs and methods."""
import argparse
from recyclevision.evaluation.benchmark import BenchmarkConfig, run_benchmark, build_methods


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", required=True)
    p.add_argument("--images")
    p.add_argument("--checkpoint")
    p.add_argument("--output", default="results/robustness")
    p.add_argument("--methods", nargs="+", default=["grabcut", "box_otsu"],
                   choices=["grabcut", "box_otsu", "sam"])
    p.add_argument("--levels", nargs="+", type=float, default=[0, 0.05, 0.10, 0.20])
    p.add_argument("--mode", choices=["expand", "shift", "shrink"], default="expand")
    p.add_argument("--limit-images", type=int, default=12)
    p.add_argument("--max-objects-per-image", type=int, default=4)
    p.add_argument("--max-side", type=int, default=1024)
    a = p.parse_args()
    engines = None
    for level in a.levels:
        cfg = BenchmarkConfig(annotations=a.annotations, images=a.images,
                              output=f"{a.output}/{a.mode}_{int(level*100):02d}pct",
                              methods=tuple(a.methods), checkpoint=a.checkpoint,
                              box_jitter=level, jitter_mode=a.mode,
                              limit_images=a.limit_images,
                              max_objects_per_image=a.max_objects_per_image,
                              max_side=a.max_side, save_previews=1)
        if engines is None:
            engines = build_methods(cfg)  # Load SAM checkpoint only once for the sweep.
        run_benchmark(cfg, engines_override=engines)


if __name__ == "__main__":
    main()

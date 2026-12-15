"""Measure GPU training throughput and peak memory without saving a trained model."""
import argparse
import json
import time
import torch
from segmentation.model import build_model
from segmentation.losses import segmentation_loss
from segmentation.utils import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--batches", default="4,8,16")
    args = p.parse_args()
    torch.set_num_threads(6)
    results = []
    for batch in map(int, args.batches.split(",")):
        torch.cuda.empty_cache()
        model = optimizer = image = target = output = loss = None
        try:
            model = build_model({"width": args.width, "context": True, "boundary": True}).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            scaler = torch.amp.GradScaler("cuda")
            image = torch.randn(batch, 3, args.size, args.size, device="cuda")
            target = torch.randint(0, 4, (batch, args.size, args.size), device="cuda")
            torch.cuda.reset_peak_memory_stats()
            began = None
            for step in range(args.steps+3):
                if step == 3:
                    torch.cuda.synchronize()
                    began = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda"):
                    output = model(image)
                    loss, _ = segmentation_loss(output, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            torch.cuda.synchronize()
            seconds = time.perf_counter()-began
            result = {"batch": batch, "size": args.size, "width": args.width,
                      "images_per_second": args.steps*batch/seconds,
                      "peak_GiB": torch.cuda.max_memory_allocated()/1024**3,
                      "note": "synthetic tensors; excludes disk loading and validation"}
        except torch.cuda.OutOfMemoryError:
            result = {"batch": batch, "out_of_memory": True}
        finally:
            del model, optimizer, image, target, output, loss
            torch.cuda.empty_cache()
        print(json.dumps(result), flush=True)
        results.append(result)
    write_json("runs/benchmark.json", results)


if __name__ == "__main__":
    main()

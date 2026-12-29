"""pub4.py - Phase 4 public-weight models outside the VLM test, first-pass check (S-infer).

    python p4/pub4.py --model sam3        # sam3 sd3 qwen2audio
sam3        SAM 3 (Meta 2025, Transformers): text prompt "car" on 200 KITTI images; F1 at box IoU 0.5 against the Car / Van boxes
            (DontCare regions ignored). Pass: repeated output equal and F1 > 0.1 (reference: one full-image box per frame, about 0)
sd3         Stable Diffusion 3 Medium (Esser et al. 2024) without the T5 encoder: 8 prompts, CLIP similarity to the own prompt minus
            the mean of the other prompts > 0, same seed gives the same image
qwen2audio  Qwen2-Audio 7B (Chu et al. 2024): 120 synthetic sounds (steady beep, white noise, siren sweep), asked which one it is;
            pass: repeated replies equal and accuracy > 0.45 (chance 1/3)
"""
import argparse

import numpy as np
import torch

from p4common import DS, clean_hf, finish, gpu_note, guarded, make_run, need_access

NOTE = {"sam3": "SAM 3, text-prompted instance segmentation", "sd3": "Stable Diffusion 3 Medium, no T5 encoder, 28 steps",
        "qwen2audio": "Qwen2-Audio 7B Instruct"}
DEV = "cuda"


def iou(a, b):
    """boxes xyxy [n 4], [m 4]"""
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.clip(rb - lt, 0, None).prod(-1)
    ar = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)                                                       # noqa: E731
    return i / (ar(a)[:, None] + ar(b)[None] - i + 1e-9)


def match(det, sc, gt, ign):
    """greedy matching at IoU 0.5 -> tp, fp, fn; unmatched detections mostly inside an ignored region are dropped"""
    used, tp, fp = np.zeros(len(gt), bool), 0, 0
    for d in det[np.argsort(-sc)]:
        v = np.where(used, 0, iou(d[None], gt)[0]) if len(gt) else np.zeros(0)
        if len(v) and v.max() >= 0.5:
            used[v.argmax()] = True
            tp += 1
            continue
        if len(ign):
            i = np.clip(np.minimum(d[2:], ign[:, 2:]) - np.maximum(d[:2], ign[:, :2]), 0, None).prod(-1)
            if i.max() > 0.5 * max(1e-9, (d[2:] - d[:2]).prod()):
                continue
        fp += 1
    return tp, fp, int((~used).sum())


def sam3(run):
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    mid = need_access("facebook/sam3")
    proc, net = Sam3Processor.from_pretrained(mid), Sam3Model.from_pretrained(mid, torch_dtype=torch.float32).to(DEV).eval()

    def det(im):
        x = proc(images=im, text="car", return_tensors="pt").to(DEV)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            o = net(**x)
        r = proc.post_process_instance_segmentation(o, threshold=0.5, mask_threshold=0.5, target_sizes=[im.size[::-1]])[0]
        return r["boxes"].float().cpu().numpy().reshape(-1, 4), r["scores"].float().cpu().numpy()
    root, T, same, n = DS / "KITTI_Object" / "training", np.zeros(3), None, 0
    for i in (DS / "KITTI_5k" / "ImageSets" / "val.txt").read_text().split():
        ip, lp = root / "image_2" / f"{i}.png", root / "label_2" / f"{i}.txt"
        if not (ip.exists() and lp.exists()):
            continue
        im = Image.open(ip).convert("RGB")
        L = [p.split() for p in lp.read_text().splitlines()]
        g, ig = (np.array([[float(v) for v in p[4:8]] for p in L if p and p[0] in c]).reshape(-1, 4)
                 for c in (("Car", "Van"), ("DontCare", "Truck", "Tram", "Misc")))
        b, s = det(im)
        if same is None:
            same = np.allclose(b, det(im)[0], atol=0.5)
        T += match(b, s, g, ig)
        n += 1
        if n % 20 == 0:
            run.log(n, f1=float(2 * T[0] / max(1, 2 * T[0] + T[1] + T[2])))
        if n == 200 or run.out_of_time():
            break
    f1 = float(2 * T[0] / max(1, 2 * T[0] + T[1] + T[2]))
    ok = bool(same) and f1 > 0.1
    return finish(run, "pass" if ok else "fail", "stable, above 0.1" if ok else ("output differs" if not same else "F1 not above 0.1"),
                  "F1 at box IoU 0.5 (text prompt 'car')", round(f1, 4), 0.1,
                  f"{NOTE['sam3']}; {n} images, tp / fp / fn {T.astype(int).tolist()}{gpu_note()}")


def sd3(run):
    from diffusers import StableDiffusion3Pipeline
    from transformers import CLIPModel, CLIPProcessor
    mid = need_access("stabilityai/stable-diffusion-3-medium-diffusers")
    pipe = StableDiffusion3Pipeline.from_pretrained(mid, text_encoder_3=None, tokenizer_3=None, torch_dtype=torch.float16).to(DEV)
    pipe.set_progress_bar_config(disable=True)
    P = ["a photo of a red sports car on a road", "a photo of a wooden chair in a white room", "a photo of a dog running on grass",
         "a photo of a warehouse with a forklift", "a photo of a bowl of oranges", "a photo of a snowy mountain",
         "a photo of a sailing boat on the sea", "a photo of an office desk with a computer"]

    def gen(p):
        return pipe(p, num_inference_steps=28, guidance_scale=7.0, height=1024, width=1024,
                    generator=torch.Generator("cpu").manual_seed(777)).images[0]
    ims = []
    for k, p in enumerate(P):
        ims.append(gen(p))
        ims[-1].resize((512, 512)).save(run.dir / f"sample_{k}.jpg", quality=88)
        run.log(k, done=k + 1)
    same = np.abs(np.asarray(gen(P[0]), float) - np.asarray(ims[0], float)).mean() < 1.0
    del pipe
    torch.cuda.empty_cache()
    c = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(DEV).eval()
    x = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")(text=P, images=ims, return_tensors="pt", padding=True).to(DEV)
    with torch.no_grad():
        o = c(**x)
        S = (torch.nn.functional.normalize(o.image_embeds, dim=-1) @ torch.nn.functional.normalize(o.text_embeds, dim=-1).T).cpu().numpy()
    n = len(P)
    m = float(np.mean([S[i, i] - (S[i].sum() - S[i, i]) / (n - 1) for i in range(n)]))
    ok = bool(same) and m > 0
    return finish(run, "pass" if ok else "fail", "stable, prompts matched" if ok else ("output differs" if not same else "no prompt match"),
                  "CLIP margin (own prompt - other prompts)", round(m, 4), 0.0,
                  f"{NOTE['sd3']}; top-1 prompt retrieval {int((S.argmax(1) == np.arange(n)).sum())}/{n}{gpu_note()}")


def qwen2audio(run):
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
    mid = need_access("Qwen/Qwen2-Audio-7B-Instruct")
    proc = AutoProcessor.from_pretrained(mid)
    net = Qwen2AudioForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.bfloat16).to(DEV).eval()
    sr, rng, opts = proc.feature_extractor.sampling_rate, np.random.default_rng(777), ["beep", "noise", "siren"]
    t = np.arange(3 * sr) / sr

    def sound(c):
        if c == 0:
            y = np.sin(2 * np.pi * rng.uniform(600, 1200) * t)
        elif c == 1:
            y = rng.normal(size=len(t)) * 0.35
        else:
            f = 900 + 400 * np.sin(2 * np.pi * rng.uniform(0.6, 1.2) * t)
            y = np.sin(2 * np.pi * np.cumsum(f) / sr)
        return (y * rng.uniform(0.2, 0.6)).astype(np.float32)
    q = "Which sound is this: a steady beep, white noise, or a siren? Answer with one word: beep, noise or siren."
    text = proc.apply_chat_template([{"role": "user", "content": [{"type": "audio", "audio_url": "x"}, {"type": "text", "text": q}]}],
                                    add_generation_prompt=True, tokenize=False)

    def ans(y):
        x = proc(text=text, audio=[y], sampling_rate=sr, return_tensors="pt").to(DEV)
        x = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in x.items()}
        with torch.no_grad():
            o = net.generate(**x, max_new_tokens=12, do_sample=False)
        return proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].lower()
    hit, conf, same = 0, np.zeros((3, 4), int), True
    for k in range(120):
        y = sound(k % 3)
        r = ans(y)
        if k < 5:
            same = same and r == ans(y)
        f = [(r.find(o), i) for i, o in enumerate(opts) if o in r]
        p = min(f)[1] if f else 3
        conf[k % 3, p] += 1
        hit += p == k % 3
        if k % 20 == 0:
            run.log(k, acc=hit / (k + 1))
        if run.out_of_time():
            break
    acc = hit / (k + 1)
    ok = same and acc > 0.45
    return finish(run, "pass" if ok else "fail", "stable, above chance" if ok else ("output differs" if not same else "not above 0.45"),
                  "accuracy (3 synthetic sound classes)", round(acc, 4), 0.3333,
                  f"{NOTE['qwen2audio']}; rows beep / noise / siren, columns + unparsed {conf.tolist()}{gpu_note()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["sam3", "sd3", "qwen2audio"])
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    run = make_run(f"pub4_{a.model}", "P4_PUB", "S-infer", a.max_min)
    guarded(run, NOTE[a.model], lambda: {"sam3": sam3, "sd3": sd3, "qwen2audio": qwen2audio}[a.model](run))
    clean_hf({"sam3": "facebook/sam3", "sd3": "stabilityai/stable-diffusion-3-medium-diffusers",
              "qwen2audio": "Qwen/Qwen2-Audio-7B-Instruct"}[a.model])


if __name__ == "__main__":
    main()

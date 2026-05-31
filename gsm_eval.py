import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import time, argparse, re, json

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
parser.add_argument("--scale", type=float, default=3.0)
parser.add_argument("--max_new_tokens", type=int, default=1024)
parser.add_argument("--num", type=int, default=50, help="number of problems to evaluate")
parser.add_argument("--no_cosine", action="store_true", help="skip cosine, run baseline only")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16

print(f"Loading {args.model}...")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    args.model, trust_remote_code=True,
    torch_dtype=dtype, device_map="auto",
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model_device = next(model.parameters()).device
print(f"Loaded in {time.time()-t0:.1f}s on {model_device}")

V = model.config.vocab_size
try:
    embed_weight = model.get_input_embeddings().weight.detach()
except AttributeError:
    embed_weight = model.lm_head.weight.detach()
embed_norm = F.normalize(embed_weight, dim=-1)

if hasattr(model, 'model'):
    backbone = model.model
elif hasattr(model, 'transformer'):
    backbone = model.transformer
else:
    backbone = model

print("Loading MATH (Hendrycks et al.)...")
ds = load_dataset("nlile/hendrycks-MATH-benchmark", split=f"test[:{args.num}]")

def sample(logits, temperature=0.6, top_p=0.95):
    logits = logits / temperature
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, stable=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cum_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = float('-inf')
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

def extract_answer(text):
    # pattern: \boxed{NUMBER} at the end
    m = re.search(r"\\boxed\{(-?\d+(?:\.\d+)?)\}", text)
    if m:
        return m.group(1)
    # pattern: #### NUMBER (GSM8K reference format)
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text)
    if m:
        return m.group(1)
    return None

def generate_with_correction(prompt_ids, max_new_tokens=512):
    model.eval()
    past = None
    generated = prompt_ids.clone()
    hit_limit = True
    for _ in range(max_new_tokens):
        with torch.no_grad():
            outputs = backbone(
                generated if past is None else generated[:, -1:],
                past_key_values=past, use_cache=True,
            )
            past = outputs.past_key_values
            hs = outputs.last_hidden_state[:, -1, :]
            logits = model.lm_head(hs)
        correction = (F.normalize(hs, dim=-1) @ embed_norm.T) * args.scale
        logits += correction.to(logits.dtype)
        token = sample(logits)
        if token.item() == tokenizer.eos_token_id:
            hit_limit = False
            break
        generated = torch.cat([generated, token], dim=-1)
    return generated[0], hit_limit

def generate_baseline(prompt_ids, max_new_tokens=512):
    model.eval()
    past = None
    generated = prompt_ids.clone()
    hit_limit = True
    for _ in range(max_new_tokens):
        with torch.no_grad():
            outputs = model(
                generated if past is None else generated[:, -1:],
                past_key_values=past, use_cache=True,
            )
            past = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
        token = sample(logits[:, :V])
        if token.item() == tokenizer.eos_token_id:
            hit_limit = False
            break
        generated = torch.cat([generated, token], dim=-1)
    return generated[0], hit_limit

results = {"baseline": {}, "cosine": {}}
for label, gen_fn, store in [
    ("BASELINE", generate_baseline, results["baseline"]),
    ("COSINE", generate_with_correction, results["cosine"]),
]:
    if label == "COSINE" and args.no_cosine:
        continue
    correct = 0
    total = 0
    truncated = 0
    total_gen_tokens = 0
    t_start = time.time()
    for i, example in enumerate(ds):
        question = example["problem"]
        answer = example["answer"]
        messages = [{"role": "user", "content": f"{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}."}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(model_device)
        prompt_len = inputs["input_ids"].shape[1]
        full_ids, hit_limit = gen_fn(inputs["input_ids"], max_new_tokens=args.max_new_tokens)
        gen_len = full_ids.shape[0] - prompt_len
        total_gen_tokens += gen_len
        output_text = tokenizer.decode(full_ids[prompt_len:], skip_special_tokens=True)
        predicted = extract_answer(output_text)
        expected = str(answer).strip()
        if hit_limit:
            truncated += 1
            print(f"  [WARNING] Hit max_new_tokens limit ({args.max_new_tokens}) - generation truncated!")
        correct += 1 if (predicted is not None and expected is not None and predicted == expected) else 0
        total += 1
        subj = example.get("subject", "")
        lvl = example.get("level", "")
        subj_str = f" [{subj} L{lvl}]" if subj else ""
        print(f"[{label}] #{i}{subj_str} ({gen_len} tok) pred={predicted} expected={expected} {'[OK]' if predicted == expected else '[FAIL]'}")
        print(f"  Q: {question}")
        print(f"  A: {output_text}")
        print()
    acc = correct / total * 100 if total > 0 else 0
    elapsed = time.time() - t_start
    avg_len = total_gen_tokens / total if total > 0 else 0
    store["accuracy"] = acc
    store["correct"] = correct
    store["total"] = total
    store["truncated"] = truncated
    store["avg_len"] = avg_len
    store["time"] = elapsed
    print(f"[{label}] Done: {correct}/{total}={acc:.1f}% ({elapsed:.0f}s)")

print("\n" + "=" * 50)
print("RESULTS")
print("=" * 50)
for label, store in [("BASELINE", results["baseline"]), ("COSINE", results["cosine"])]:
    if store:
        print(f"{label}: {store['correct']}/{store['total']}={store['accuracy']:.1f}% | truncated={store['truncated']}/{store['total']} | avg_len={store['avg_len']:.0f} tokens ({store['time']:.0f}s)")

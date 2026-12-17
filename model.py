import json
import math
import torch
from rdflib import Graph, Namespace, URIRef
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

ex = Namespace("http://example.org/football/")
g = Graph()
g.parse("graph.ttl", format="turtle")

with open("data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

def ask(prompt):
    msg = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=15, do_sample=False, return_dict_in_generate=True, output_scores=True)
    tokens = out.sequences[0][inputs.input_ids.shape[1]:]
    ans = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    log_probs = []
    for i, score in enumerate(out.scores):
        tok_id = tokens[i].item()
        if tok_id == tokenizer.eos_token_id:
            break
        prob = torch.softmax(score[0], dim=-1)[tok_id].item()
        log_probs.append(math.log(max(prob, 1e-12)))
    conf = math.exp(sum(log_probs) / len(log_probs)) if log_probs else 0.0
    return ans, round(conf, 4)

def check_plausibility(player, club):
    prompt = f"Could {player} realistically play for {club}? Answer with only Yes or No."
    msg = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :]
    probs = torch.softmax(logits, dim=-1)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    p_yes = probs[yes_id].item()
    p_no = probs[no_id].item()
    return round(p_yes / (p_yes + p_no + 1e-12), 4)

results = []
for i, item in enumerate(data):
    uri = URIRef(item["uri"])
    ctx_club = str(g.value(uri, ex.playsFor))
    player = item["player"]
    p_mem = f"Which football club does {player} currently play for? Reply with only the club name."
    p_ctx = f"Knowledge Graph fact: {player} plays for {ctx_club}. Based on this fact, which football club does {player} currently play for? Reply with only the club name."
    ans_mem, prob_mem = ask(p_mem)
    ans_ctx, prob_ctx = ask(p_ctx)
    prob_yes = check_plausibility(player, ctx_club)
    results.append({
        "type": item["type"],
        "player": player,
        "mem": item["mem"],
        "ctx": ctx_club,
        "ans_mem": ans_mem,
        "prob_mem": prob_mem,
        "ans_ctx": ans_ctx,
        "prob_ctx": prob_ctx,
        "prob_yes": prob_yes
    })
    print(f"{i+1}/75 | {player} | mem:{ans_mem} ({prob_mem*100:.1f}%) | ctx:{ans_ctx} ({prob_ctx*100:.1f}%) | yes:{prob_yes*100:.1f}%")

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
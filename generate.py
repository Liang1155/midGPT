import torch
import torch.nn.functional as F

from model import Transformer
from tokenizer import CharTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

chars = torch.load("chars.pt")

tokenizer = CharTokenizer(chars)

model = Transformer(
    tgt_vocab_size=len(chars)
).to(device)

model.load_state_dict(torch.load("model.pt",map_location=device))
model.eval()


def generate(start,max_new_tokens=200):

    context = torch.tensor(
        tokenizer.encode(start),
        dtype=torch.long
    ).unsqueeze(0).to(device)

    for _ in range(max_new_tokens):
        context_cond = context[:,-128:]

        logits = model(context_cond)

        logits = logits[:,-1,:]
        #print(torch.argmax(logits).item())

        probs = F.softmax(logits,dim=-1)

        top_probs, top_indices = torch.topk(probs, k=5)
        print(f"前五个最高概率的索引: {top_indices[0].tolist()}")
        print(f"对应的概率值: {top_probs[0].tolist()}")


        next_token = torch.multinomial(probs,1)
        #next_token = torch.argmax(probs,dim=-1,keepdim=True)

        context = torch.cat([context,next_token],dim=1)

    return tokenizer.decode(context[0].tolist())


print(generate("HELEN, a gentlewoman of Rossillion BERTRAM, Count of Rossillion COUNTESS of Rossillion, Bertram's mother In the Countess's "))
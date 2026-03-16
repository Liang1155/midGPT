import torch
from model import Transformer
from dataset import get_batch
from tokenizer import BPETokenizer
import os

# 下面三条都是我去找的加速方法
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


device = "cuda" if torch.cuda.is_available() else "cpu"

data_dir = "Shakespeare"
texts = []
for file in os.listdir(data_dir):
    if file.endswith(".txt"):
        path = os.path.join(data_dir,file)
        with open(path,"r",encoding='utf-8') as f:
            texts.append(f.read())
text = "\n".join(texts)
print(len(text))


tokenizer = BPETokenizer()

data = torch.tensor(tokenizer.encode(text),dtype=torch.long)

model = Transformer(
    tgt_vocab_size=tokenizer.vocab_size
).to(device)

optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4)
criterion = torch.nn.CrossEntropyLoss()

block_size = 128
batch_size = 32

for step in range(10000):

    x,y = get_batch(data,batch_size,block_size)

    x = x.to(device)
    y = y.to(device)

    logits = model(x)

    loss = criterion(
        logits.view(-1,logits.size(-1)),
        y.view(-1)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 10 == 0:
        print(step,loss.item())

torch.save(model.state_dict(),"model.pt")
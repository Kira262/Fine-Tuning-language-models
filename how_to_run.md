python3 -m venv .language
source .language/bin/activate
pip install -r requirements.txt

python scripts/generate_dataset.py   # already done; rerun if you edit seed/vocab
python scripts/train.py              # ~1–4 hours on CPU, writes checkpoints/falcon-h1-tiny-romanised
python scripts/infer.py --language gujarati --text "where are the products"
python scripts/eval.py

## RUN the test manually
python scripts/infer.py --model checkpoints/falcon-h1-tiny-romanised-s500/checkpoint-350 --language gujarati





## Error
(.language) (base) vezingg@Priyanshu:~/language conversion$ python scripts/train.py
Loading tokenizer and model: tiiuae/Falcon-H1-Tiny-90M-Instruct
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
config.json: 100%|█████████████████████████| 1.62k/1.62k [00:00<00:00, 429kB/s]
tokenizer_config.json: 100%|██████████████| 99.7k/99.7k [00:00<00:00, 85.2MB/s]
tokenizer.json: 100%|█████████████████████| 2.35M/2.35M [00:00<00:00, 12.1MB/s]
special_tokens_map.json: 100%|████████████| 7.69k/7.69k [00:00<00:00, 20.4MB/s]
chat_template.jinja: 100%|████████████████| 2.71k/2.71k [00:00<00:00, 12.6MB/s]
Tokenizer fragmentation probe (English-centric vocab is expected):
  'badha'      -> ['bad', 'ha']
  'che'        -> ['che']
  'tamaru'     -> ['t', 'amar', 'u']
  'kyaan'      -> ['ky', 'a', 'an']
  'chahiye'    -> ['ch', 'ah', 'iy', 'e']
  'hain'       -> ['h', 'ain']
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!
model.safetensors: downloading bytes: █████████████████████|  160MB, 5.08MB/s  
model.safetensors: reconstructing file: 100%|█████|  182MB /  182MB, 13.3MB/s  
Loading weights: 100%|█████████████████████| 386/386 [00:00<00:00, 4512.81it/s]
generation_config.json: 100%|██████████████████| 152/152 [00:00<00:00, 675kB/s]
Trainable parameters: 91,131,072 (full fine-tune)
Generating train split: 6400 examples [00:00, 876009.06 examples/s]
Map: 100%|███████████████████████| 6400/6400 [00:00<00:00, 35003.03 examples/s]
Generating train split: 800 examples [00:00, 410301.20 examples/s]
Map:   0%|                                      | 0/800 [00:00<?, ? examples/s



## TRY:1

(.language) (base) vezingg@Priyanshu:~/language conversion$ python scripts/infer.py --model checkpoints/falcon-h1-tiny-romanised-s500/checkpoint-350 --language gujarati
Loading checkpoints/falcon-h1-tiny-romanised-s500/checkpoint-350
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!
Loading weights: 100%|█| 386/386 [00:00<00:00, 2258.7
Interactive mode. Type an English sentence, or 'quit'.
Prefix with 'hindi:' or 'gujarati:' to switch language for one line.
[gujarati] > these are the products
[transformers] Ignoring clean_up_tokenization_spaces=True for BPE tokenizer TokenizersBackend. The clean_up_tokenization post-processing step is designed for WordPiece tokenizers and is destructive for BPE (it strips spaces before punctuation). Set clean_up_tokenization_spaces=False to suppress this warning, or set clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=True to force cleanup anyway.
Aa badha products che
[gujarati] > Do you have the list of products?
Tame list rakho chho?
[gujarati] > I want to buy 2 bangles and 5 bacelets can you show me the available products?
Mane available products moklo
[gujarati] > hindi
Hamare paas hai
[gujarati] > hindi:
[hindi] > these are the products
Yeh products hain
[hindi] > Do you have the list of products?
Aapke paas list hai?
[hindi] > I want to buy 2 bangles and 5 bacelets can you show me the available products?
Mujhe available products dikhao
[hindi] > 
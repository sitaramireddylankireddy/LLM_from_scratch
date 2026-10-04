from datasets import load_dataset
ds = load_dataset('roneneldan/TinyStories', split='train')
print(repr(ds[0]['text']))
print('---')
print(repr(ds[1]['text']))


from tokenizers import Tokenizer
t = Tokenizer.from_file('tokenizer/tokenizer.json')
enc = t.encode('Once upon a time, there was a little girl named Lily.')
print(enc.tokens); print(enc.ids)


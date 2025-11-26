"""Quick test for WordCharTokenizer"""
from src.tokenizer import WordCharTokenizer

test_text = "Add 2 Tbsp. cast-iron skillet, ½ cup milk, 3–4 minutes at 350°F"

print("Testing WordCharTokenizer...")
tokenizer = WordCharTokenizer(min_word_freq=1)
tokenizer.train(test_text)

print(f"\nVocabulary size: {tokenizer.vocab_size}")
print(f"\nTokenization of test text:")
tokens = tokenizer._tokenize_text(test_text)
print(f"Tokens: {tokens}")

print(f"\nEncoding test...")
encoded = tokenizer.encode(test_text)
print(f"Encoded length: {len(encoded)}")

print(f"\nDecoding test...")
decoded = tokenizer.decode(encoded)
print(f"Original: {test_text}")
print(f"Decoded:  {decoded}")
print(f"\nMatch: {test_text.strip().lower() == decoded.strip().lower()}")


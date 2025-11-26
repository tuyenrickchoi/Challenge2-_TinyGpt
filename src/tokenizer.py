"""
Improved tokenizer for Tiny-GPT with subword/word-level capabilities
"""
import pickle
import os
import re
from collections import Counter, defaultdict


class CharTokenizer:
    """Character-level tokenizer (original simple version)"""
    
    def __init__(self):
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        
    def train(self, text):
        """Build vocabulary from text"""
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        
    def encode(self, text):
        """Convert text to list of indices"""
        return [self.char_to_idx[ch] for ch in text]
    
    def decode(self, indices):
        """Convert list of indices to text with improved spacing"""
        text = ''.join([self.idx_to_char.get(i, '') for i in indices])
        
        # Post-process to improve readability
        # Add spaces around punctuation for better readability
        import re
        # Add space after punctuation if followed by letter
        text = re.sub(r'([.!?])([A-Za-z])', r'\1 \2', text)
        # Add space before capital letters (likely new words)
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
        # Fix multiple spaces
        text = re.sub(r' +', ' ', text)
        
        return text
    
    def save(self, path):
        """Save tokenizer to file"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'tokenizer_type': 'char',
                'char_to_idx': self.char_to_idx,
                'idx_to_char': self.idx_to_char,
                'vocab_size': self.vocab_size
            }, f)
    
    def load(self, path):
        """Load tokenizer from file"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.char_to_idx = data['char_to_idx']
            self.idx_to_char = data['idx_to_char']
            self.vocab_size = data['vocab_size']
    
    def __len__(self):
        return self.vocab_size


class WordCharTokenizer:
    """
    Word + Character hybrid tokenizer (stronger than pure character-level)
    
    Common words are tokenized as single units, rare/unknown words 
    are split character-by-character for better vocabulary utilization.
    
    Handles cooking-specific patterns:
    - Hyphenated words: "cast-iron", "well-done"
    - Measurements: "2 Tbsp.", "½ cup", "3–4 minutes"
    - Fractions: "½", "¼", "¾"
    - Special cooking terms
    """
    
    def __init__(self, min_word_freq=2):
        """
        Args:
            min_word_freq: Minimum frequency for a word to be in vocabulary.
                          Words below this are split character-by-character.
        """
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.min_word_freq = min_word_freq
        self.vocab_size = 0
        self.word_vocab_size = 0
        self.char_vocab_size = 0
        self._special_tokens = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<BOW>': 2,  # Beginning of word
            '<EOW>': 3,  # End of word
        }
        
    def _tokenize_text(self, text):
        """
        Tokenize text into tokens, handling cooking-specific patterns.
        
        Returns:
            List of tokens
        """
        tokens = []
        i = 0
        
        while i < len(text):
            # Skip whitespace (we'll add spaces back in decode if needed)
            if text[i].isspace():
                i += 1
                continue
            
            matched = False
            
            # Try to match complex patterns first (order matters!)
            
            # 1. Measurements: "2 Tbsp.", "1 cup", "3 tsp.", "½ cup"
            # Pattern: number + optional space + unit
            measurement_match = re.match(
                r'(\d+\.?\d*|½|¼|¾|⅓|⅔|⅛|⅜|⅝|⅞)\s*(Tbsp?\.|tsp?\.|cup|cups|oz\.|lb\.|g|kg|ml|l|pt\.|qt\.|teaspoon|tablespoon)',
                text[i:], re.IGNORECASE
            )
            if measurement_match:
                tokens.append(measurement_match.group(0).strip())
                i += measurement_match.end()
                matched = True
                continue
            
            # 2. Number ranges: "3–4", "5-10", "350°F"
            range_match = re.match(r'(\d+[–-]\d+|\d+°[CF])', text[i:])
            if range_match:
                tokens.append(range_match.group(0))
                i += range_match.end()
                matched = True
                continue
            
            # 3. Hyphenated words: "cast-iron", "well-done", "pre-heat"
            hyphen_match = re.match(r'[a-zA-Z]+(?:-[a-zA-Z]+)+', text[i:])
            if hyphen_match:
                tokens.append(hyphen_match.group(0))
                i += hyphen_match.end()
                matched = True
                continue
            
            # 4. Fractions (standalone)
            if text[i] in '½¼¾⅓⅔⅛⅜⅝⅞':
                tokens.append(text[i])
                i += 1
                matched = True
                continue
            
            # 5. Regular words
            word_match = re.match(r'[a-zA-Z]+', text[i:])
            if word_match:
                tokens.append(word_match.group(0))
                i += word_match.end()
                matched = True
                continue
            
            # 6. Numbers
            num_match = re.match(r'\d+\.?\d*', text[i:])
            if num_match:
                tokens.append(num_match.group(0))
                i += num_match.end()
                matched = True
                continue
            
            # 7. Punctuation and special characters
            if not matched:
                tokens.append(text[i])
                i += 1
        
        return tokens
        
    def train(self, text):
        """Build vocabulary from text"""
        print("Tokenizing text (this may take a while for large files)...")
        text_len = len(text)
        
        # Extract tokens with improved tokenization (with progress for large files)
        if text_len > 1000000:  # For files > 1MB, show progress
            print(f"Processing {text_len:,} characters...")
            # Process in chunks for very large files
            chunk_size = 500000  # Process 500k chars at a time
            tokens = []
            for i in range(0, text_len, chunk_size):
                chunk = text[i:i+chunk_size]
                chunk_tokens = self._tokenize_text(chunk)
                tokens.extend(chunk_tokens)
                if (i // chunk_size) % 10 == 0:
                    print(f"  Processed {min(i+chunk_size, text_len):,} / {text_len:,} characters...")
        else:
            tokens = self._tokenize_text(text)
        
        print(f"Counting tokens (found {len(tokens):,} tokens)...")
        word_counts = Counter(tokens)
        
        # Build word vocabulary (only frequent words)
        print("Building vocabulary...")
        word_idx = len(self._special_tokens)
        for word, count in word_counts.most_common():
            if count >= self.min_word_freq:
                self.word_to_idx[word] = word_idx
                self.idx_to_word[word_idx] = word
                word_idx += 1
        
        # Build character vocabulary
        chars = sorted(list(set(text)))
        self.char_to_idx = {ch: i + word_idx for i, ch in enumerate(chars)}
        self.idx_to_char = {i + word_idx: ch for i, ch in enumerate(chars)}
        
        # Update sizes
        self.word_vocab_size = len(self.word_to_idx) + len(self._special_tokens)
        self.char_vocab_size = len(self.char_to_idx)
        self.vocab_size = self.word_vocab_size + self.char_vocab_size
        
        print(f"Word vocabulary: {self.word_vocab_size} tokens")
        print(f"Character vocabulary: {self.char_vocab_size} tokens")
        print(f"Total vocabulary: {self.vocab_size} tokens")
        
    def encode(self, text):
        """Convert text to list of indices"""
        tokens = []
        token_list = self._tokenize_text(text)
        
        for token in token_list:
            # Skip pure whitespace tokens (we'll preserve spacing differently)
            if token.isspace():
                # For whitespace, we can encode it as a character
                # Or skip it and let the model learn spacing from context
                continue
                
            if token in self.word_to_idx:
                # Token is in vocabulary
                tokens.append(self.word_to_idx[token])
            else:
                # Token is rare/unknown, split into characters
                for char in token:
                    if char in self.char_to_idx:
                        tokens.append(self.char_to_idx[char])
                    else:
                        # Unknown character, use <UNK>
                        tokens.append(self._special_tokens['<UNK>'])
        
        return tokens
    
    def decode(self, indices):
        """Convert list of indices to text"""
        text_parts = []
        
        for i, idx in enumerate(indices):
            token = None
            
            if idx < self.word_vocab_size:
                # Word token
                if idx in self.idx_to_word:
                    token = self.idx_to_word[idx]
                elif idx in self._special_tokens.values():
                    # Skip special tokens in decoding
                    continue
            else:
                # Character token
                if idx in self.idx_to_char:
                    token = self.idx_to_char[idx]
            
            if token is None:
                continue
            
            # Add spacing logic
            if text_parts:
                prev_token = text_parts[-1]
                prev_char = prev_token[-1]
                token_first_char = token[0]
                needs_space = False
                
                # Don't add space after punctuation that attaches (like periods, commas)
                punctuation_no_space_after = ',.;:'
                if prev_char in punctuation_no_space_after:
                    needs_space = False
                # Add space after ! or ? if next is alphanumeric
                elif prev_char in '!?' and token_first_char.isalnum():
                    needs_space = True
                # Add space after closing brackets if next is word
                elif prev_char in ')]}' and token_first_char.isalnum():
                    needs_space = True
                # Handle hyphenated words: don't add space before if previous is word
                elif token_first_char == '-' and prev_char.isalnum():
                    needs_space = False
                # Handle measurements: if token contains unit, check spacing
                elif any(unit in token.lower() for unit in ['tbsp', 'tsp', 'cup', 'oz', 'lb']):
                    # "2 Tbsp" -> token is "2 Tbsp" (no space needed)
                    # "cup" after "2" -> needs space
                    needs_space = (prev_char.isalnum() and token_first_char.isalpha())
                # Add space between alphanumeric tokens
                elif prev_char.isalnum() and token_first_char.isalnum():
                    needs_space = True
                # Numbers after words
                elif prev_char.isalpha() and token_first_char.isdigit():
                    needs_space = True
                # Words after numbers (except if it's a measurement unit that's part of token)
                elif prev_char.isdigit() and token_first_char.isalpha():
                    needs_space = True
                # Fractions: "½ cup" needs space
                elif token_first_char in '½¼¾⅓⅔⅛⅜⅝⅞' and prev_char.isalnum():
                    needs_space = True
                elif prev_char in '½¼¾⅓⅔⅛⅜⅝⅞' and token_first_char.isalpha():
                    needs_space = True
                
                if needs_space:
                    text_parts.append(' ')
            
            text_parts.append(token)
        
        # Join tokens
        result = ''.join(text_parts)
        
        # Post-processing: fix common spacing issues
        # But preserve special patterns like "2 Tbsp." or "3–4 minutes"
        # Add space around certain punctuation if missing
        result = re.sub(r'([.!?])([A-Za-z])', r'\1 \2', result)  # "word.Word" -> "word. Word"
        result = re.sub(r'([a-z])([A-Z])', r'\1 \2', result)     # "wordWord" -> "word Word"
        
        return result
    
    def save(self, path):
        """Save tokenizer to file"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'tokenizer_type': 'wordchar',
                'word_to_idx': self.word_to_idx,
                'idx_to_word': self.idx_to_word,
                'char_to_idx': self.char_to_idx,
                'idx_to_char': self.idx_to_char,
                'vocab_size': self.vocab_size,
                'word_vocab_size': self.word_vocab_size,
                'char_vocab_size': self.char_vocab_size,
                'min_word_freq': self.min_word_freq,
                '_special_tokens': self._special_tokens,
            }, f)
    
    def load(self, path):
        """Load tokenizer from file"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.word_to_idx = data.get('word_to_idx', {})
            self.idx_to_word = data.get('idx_to_word', {})
            self.char_to_idx = data.get('char_to_idx', {})
            self.idx_to_char = data.get('idx_to_char', {})
            self.vocab_size = data.get('vocab_size', 0)
            self.word_vocab_size = data.get('word_vocab_size', 0)
            self.char_vocab_size = data.get('char_vocab_size', 0)
            self.min_word_freq = data.get('min_word_freq', 2)
            self._special_tokens = data.get('_special_tokens', {
                '<PAD>': 0,
                '<UNK>': 1,
                '<BOW>': 2,
                '<EOW>': 3,
            })
    
    def __len__(self):
        return self.vocab_size


class ByteBPETokenizer:
    """
    Byte-level BPE tokenizer for cooking domain.
    Preserves exact spelling/punctuation and keeps vocab compact (1-2k tokens).
    """

    def __init__(self, vocab_size=1500, min_frequency=2):
        if vocab_size < 260:
            raise ValueError("vocab_size must be >= 260 (special + byte tokens)")

        self.target_vocab_size = vocab_size
        self.min_frequency = min_frequency

        self.special_tokens = {
            '<PAD>': 0,
            '<UNK>': 1,
        }
        self.byte_offset = len(self.special_tokens)

        self.token_to_id = {}
        self.id_to_bytes = {}
        self.bpe_ranks = {}
        self.merge_map = {}
        self.vocab_size = 0
        self.next_id = 0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _init_base_vocab(self):
        """Initialize special tokens + 256 byte tokens."""
        self.token_to_id = {}
        self.id_to_bytes = {}

        for token, idx in self.special_tokens.items():
            self.token_to_id[(token,)] = idx
            self.id_to_bytes[idx] = tuple()

        for byte in range(256):
            token_id = self.byte_offset + byte
            self.token_to_id[(byte,)] = token_id
            self.id_to_bytes[token_id] = (byte,)

        self.next_id = self.byte_offset + 256
        self.vocab_size = self.next_id

    @staticmethod
    def _split_text(text):
        """Keep whitespace chunks separate so merges don't cross boundaries."""
        return re.findall(r'\S+|\s+', text)

    def _text_to_sequences(self, text):
        """Convert text into Counter of byte-id sequences."""
        sequences = Counter()
        for chunk in self._split_text(text):
            byte_seq = chunk.encode('utf-8')
            if not byte_seq:
                continue
            token_seq = tuple(self.byte_offset + b for b in byte_seq)
            sequences[token_seq] += 1
        return sequences

    @staticmethod
    def _get_pair_stats(sequences):
        """Count adjacent token pairs weighted by frequency."""
        stats = Counter()
        for seq, freq in sequences.items():
            if len(seq) < 2:
                continue
            for i in range(len(seq) - 1):
                stats[(seq[i], seq[i + 1])] += freq
        return stats

    @staticmethod
    def _merge_sequence(sequence, pair, new_id):
        """Replace occurrences of `pair` with `new_id`."""
        merged = []
        i = 0
        while i < len(sequence):
            if i < len(sequence) - 1 and sequence[i] == pair[0] and sequence[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(sequence[i])
                i += 1
        return tuple(merged)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train(self, text):
        """Train Byte-level BPE vocabulary."""
        self._init_base_vocab()
        sequences = self._text_to_sequences(text)

        merges_added = 0
        while self.vocab_size < self.target_vocab_size:
            pair_stats = self._get_pair_stats(sequences)
            if not pair_stats:
                break

            (best_pair, freq) = pair_stats.most_common(1)[0]
            if freq < self.min_frequency:
                break

            new_id = self.next_id
            self.next_id += 1
            self.vocab_size += 1

            bytes_a = self.id_to_bytes[best_pair[0]]
            bytes_b = self.id_to_bytes[best_pair[1]]
            merged_bytes = bytes_a + bytes_b
            self.id_to_bytes[new_id] = merged_bytes
            self.token_to_id[merged_bytes] = new_id

            self.merge_map[best_pair] = new_id
            self.bpe_ranks[best_pair] = merges_added
            merges_added += 1

            new_sequences = Counter()
            for seq, seq_freq in sequences.items():
                new_seq = self._merge_sequence(seq, best_pair, new_id)
                new_sequences[new_seq] += seq_freq
            sequences = new_sequences

            if self.vocab_size >= self.target_vocab_size:
                break

        print(f"ByteBPE training finished. Vocab size: {self.vocab_size}")

    def _encode_chunk(self, token_ids):
        """Apply learned merges to a single chunk."""
        if not token_ids:
            return []

        word = list(token_ids)
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            if not pairs:
                break

            ranked_pairs = [
                (self.bpe_ranks[pair], pair)
                for pair in pairs
                if pair in self.bpe_ranks
            ]
            if not ranked_pairs:
                break

            _, best_pair = min(ranked_pairs, key=lambda x: x[0])
            new_id = self.merge_map[best_pair]

            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == best_pair[0] and word[i + 1] == best_pair[1]:
                    new_word.append(new_id)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        return word

    def encode(self, text):
        tokens = []
        for chunk in self._split_text(text):
            if not chunk:
                continue

            chunk_bytes = chunk.encode('utf-8')
            chunk_ids = [self.byte_offset + b for b in chunk_bytes]
            if chunk.strip():
                tokens.extend(self._encode_chunk(chunk_ids))
            else:
                tokens.extend(chunk_ids)
        return tokens

    def decode(self, token_ids):
        byte_buffer = bytearray()
        for idx in token_ids:
            if idx in self.id_to_bytes:
                byte_buffer.extend(self.id_to_bytes[idx])
            else:
                byte_buffer.extend('�'.encode('utf-8'))
        return byte_buffer.decode('utf-8', errors='replace')

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'tokenizer_type': 'bytebpe',
                'target_vocab_size': self.target_vocab_size,
                'min_frequency': self.min_frequency,
                'special_tokens': self.special_tokens,
                'byte_offset': self.byte_offset,
                'token_to_id': self.token_to_id,
                'id_to_bytes': self.id_to_bytes,
                'bpe_ranks': self.bpe_ranks,
                'merge_map': self.merge_map,
                'vocab_size': self.vocab_size,
                'next_id': self.next_id,
            }, f)

    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.target_vocab_size = data.get('target_vocab_size', 1500)
        self.min_frequency = data.get('min_frequency', 2)
        self.special_tokens = data.get('special_tokens', {'<PAD>': 0, '<UNK>': 1})
        self.byte_offset = data.get('byte_offset', len(self.special_tokens))
        self.token_to_id = data.get('token_to_id', {})
        self.id_to_bytes = data.get('id_to_bytes', {})
        self.bpe_ranks = data.get('bpe_ranks', {})
        self.merge_map = data.get('merge_map', {})
        self.vocab_size = data.get('vocab_size', len(self.token_to_id))
        self.next_id = data.get('next_id', self.vocab_size)

    def __len__(self):
        return self.vocab_size


# Default tokenizer - can be changed to WordCharTokenizer for better performance
Tokenizer = ByteBPETokenizer  # Default to strongest tokenizer


if __name__ == "__main__":
    # Test tokenizer
    test_text = "Hello, World! Hello again. This is a test."
    
    print("Testing CharTokenizer:")
    tokenizer = CharTokenizer()
    tokenizer.train(test_text)
    encoded = tokenizer.encode("Hello")
    decoded = tokenizer.decode(encoded)
    print(f"Original: Hello")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")
    print(f"Vocab size: {tokenizer.vocab_size}\n")
    
    print("Testing WordCharTokenizer:")
    word_tokenizer = WordCharTokenizer(min_word_freq=1)
    word_tokenizer.train(test_text)
    encoded = word_tokenizer.encode("Hello World")
    decoded = word_tokenizer.decode(encoded)
    print(f"Original: Hello World")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")
    print(f"Vocab size: {word_tokenizer.vocab_size}")

    print(f"Vocab size: {tokenizer.vocab_size}")
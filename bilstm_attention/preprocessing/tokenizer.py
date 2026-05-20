import re
from collections import Counter
from typing import Dict, List, Set


def _load_stopwords(lang: str = "english") -> Set[str]:
    """Return NLTK stopwords, downloading the corpus on first use if needed."""
    try:
        import nltk
        from nltk.corpus import stopwords as _sw

        try:
            return set(_sw.words(lang))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            return set(_sw.words(lang))
    except ImportError:
        # fallback:
        return {
            "a",
            "about",
            "above",
            "after",
            "again",
            "against",
            "all",
            "am",
            "an",
            "and",
            "any",
            "are",
            "aren't",
            "as",
            "at",
            "be",
            "because",
            "been",
            "before",
            "being",
            "below",
            "between",
            "both",
            "but",
            "by",
            "can",
            "can't",
            "cannot",
            "com",
            "could",
            "couldn't",
            "did",
            "didn't",
            "do",
            "does",
            "doesn't",
            "doing",
            "don't",
            "down",
            "during",
            "each",
            "else",
            "even",
            "ever",
            "every",
            "few",
            "for",
            "from",
            "further",
            "get",
            "got",
            "had",
            "hadn't",
            "has",
            "hasn't",
            "have",
            "haven't",
            "having",
            "he",
            "he'd",
            "he'll",
            "he's",
            "her",
            "here",
            "here's",
            "hers",
            "herself",
            "him",
            "himself",
            "his",
            "how",
            "how's",
            "however",
            "i",
            "i'd",
            "i'll",
            "i'm",
            "i've",
            "if",
            "in",
            "into",
            "is",
            "isn't",
            "it",
            "it's",
            "its",
            "itself",
            "just",
            "let's",
            "like",
            "ll",
            "lot",
            "made",
            "make",
            "many",
            "may",
            "me",
            "might",
            "mine",
            "more",
            "most",
            "mustn't",
            "my",
            "myself",
            "needn't",
            "never",
            "no",
            "nor",
            "not",
            "now",
            "of",
            "off",
            "on",
            "once",
            "only",
            "or",
            "other",
            "ought",
            "our",
            "ours",
            "ourselves",
            "out",
            "over",
            "own",
            "re",
            "same",
            "shan't",
            "she",
            "she'd",
            "she'll",
            "she's",
            "should",
            "shouldn't",
            "so",
            "some",
            "such",
            "than",
            "that",
            "that's",
            "the",
            "their",
            "theirs",
            "them",
            "themselves",
            "then",
            "there",
            "there's",
            "these",
            "they",
            "they'd",
            "they'll",
            "they're",
            "they've",
            "this",
            "those",
            "through",
            "to",
            "too",
            "under",
            "until",
            "up",
            "us",
            "ve",
            "very",
            "was",
            "wasn't",
            "we",
            "we'd",
            "we'll",
            "we're",
            "we've",
            "were",
            "weren't",
            "what",
            "what's",
            "when",
            "when's",
            "where",
            "where's",
            "which",
            "while",
            "who",
            "who's",
            "whom",
            "why",
            "why's",
            "will",
            "with",
            "won't",
            "would",
            "wouldn't",
            "you",
            "you'd",
            "you'll",
            "you're",
            "you've",
            "your",
            "yours",
            "yourself",
            "yourselves",
        }


class Vocabulary:
    """Maps tokens to integer indices, reserving 0=PAD and 1=UNK."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_IDX = 0
    UNK_IDX = 1

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2word: Dict[int, str] = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self._next_idx = 2

    def build(self, tokenized_texts: List[List[str]]) -> None:
        counts = Counter(tok for tokens in tokenized_texts for tok in tokens)
        for word, freq in counts.most_common():
            if freq < self.min_freq:
                break
            if word not in self.word2idx:
                self.word2idx[word] = self._next_idx
                self.idx2word[self._next_idx] = word
                self._next_idx += 1

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.word2idx.get(t, self.UNK_IDX) for t in tokens]

    def __len__(self) -> int:
        return self._next_idx

    def __contains__(self, word: str) -> bool:
        return word in self.word2idx


class TextPreprocessor:

    def __init__(
        self,
        max_seq_len: int = 256,
        min_freq: int = 2,
        remove_stopwords: bool = True,
        lang: str = "english",
        extra_stopwords: Set[str] | None = None,
    ):
        self.max_seq_len = max_seq_len
        self.vocab = Vocabulary(min_freq)
        self._fitted = False
        self._stopwords: Set[str] = _load_stopwords(lang) if remove_stopwords else set()
        if extra_stopwords:
            self._stopwords |= {
                w.lower() for w in extra_stopwords
            }  # set union; aka extend the set

    @staticmethod
    def clean(text: str) -> str:
        text = text.lower()
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()  # normalize spaces
        return text

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return text.split()

    def _filter(self, tokens: List[str]) -> List[str]:
        if not self._stopwords:
            return tokens
        return [t for t in tokens if t not in self._stopwords]

    def fit(self, texts: List[str]) -> "TextPreprocessor":
        tokenized = [self._filter(self.tokenize(self.clean(t))) for t in texts]
        self.vocab.build(tokenized)
        self._fitted = True
        return self

    def get_tokens(self, text: str) -> List[str]:
        tokens = self._filter(self.tokenize(self.clean(text)))
        return tokens[: self.max_seq_len]

    def encode(self, text: str) -> List[int]:
        return self.vocab.encode(self.get_tokens(text))

    def encode_padded(self, text: str) -> tuple[List[int], int]:
        indices = self.encode(text)
        length = max(len(indices), 1)
        padded = indices + [Vocabulary.PAD_IDX] * (self.max_seq_len - len(indices))
        return padded, length

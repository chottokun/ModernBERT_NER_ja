from sudachipy import Dictionary, SplitMode
import spacy_alignments as tokenizations
from transformers import AutoTokenizer
import sys
import pytest

# Model name
model_name = "cl-nagoya/ruri-v3-130m"

@pytest.fixture(scope="module")
def tokenizer():
    try:
        return AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        pytest.skip(f"Model not found: {e}")

@pytest.fixture(scope="module")
def sudachi_tokenizer():
    try:
        dict_obj = Dictionary()
        tokenizer_obj = dict_obj.create()

        def _tokenizer(text):
            tokens = [m.surface() for m in tokenizer_obj.tokenize(text, SplitMode.A)]
            return tokens
        return _tokenizer
    except Exception as e:
        pytest.skip(f"Sudachi not found: {e}")

def tokenize_and_align_labels_sudachi_func(examples, tokenizer, sudachi_tokenizer_func):
    all_input_ids = []
    all_attention_mask = []
    all_labels = []

    label_list = ["O", "B-PERSON", "I-PERSON"]
    label2id = {l: i for i, l in enumerate(label_list)}

    for i, text in enumerate(examples["text"]):
        entities = examples["entities"][i]
        words = sudachi_tokenizer_func(text)

        tokenized_inputs = tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            return_offsets_mapping=True,
            return_attention_mask=True,
            add_special_tokens=True
        )

        input_ids = tokenized_inputs["input_ids"]
        attention_mask = tokenized_inputs["attention_mask"]

        # Calculate word_labels
        word_labels = ["O"] * len(words)
        word_char_spans = []
        current_char_index = 0
        for word_text in words:
            start_index = text.find(word_text, current_char_index)
            if start_index != -1:
                end_index = start_index + len(word_text)
                word_char_spans.append((start_index, end_index))
                current_char_index = end_index
            else:
                word_char_spans.append((-1, -1))

        for ent in entities:
             ent_start_char, ent_end_char = ent["span"]
             ent_type = ent["type"]

             for word_index, (word_char_start, word_char_end) in enumerate(word_char_spans):
                  if word_char_start != -1 and max(word_char_start, ent_start_char) < min(word_char_end, ent_end_char):
                       if word_char_start >= ent_start_char:
                            is_entity_start = False
                            if word_index == 0:
                                is_entity_start = True
                            else:
                                prev_word_char_start, prev_word_char_end = word_char_spans[word_index - 1]
                                prev_word_in_same_entity = False
                                if prev_word_char_start != -1:
                                     for prev_ent in entities:
                                          prev_ent_start, prev_ent_end = prev_ent["span"]
                                          prev_ent_type = prev_ent["type"]
                                          if max(prev_word_char_start, prev_ent_start) < min(prev_word_char_end, prev_ent_end) and prev_ent_type == ent_type:
                                                prev_word_in_same_entity = True
                                                break
                                if not prev_word_in_same_entity:
                                     is_entity_start = True

                            word_labels[word_index] = "B-" + ent_type if is_entity_start else "I-" + ent_type

        # NEW LOGIC START: Use word_ids()
        aligned_labels = []
        word_ids = tokenized_inputs.word_ids()
        previous_word_idx = None

        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100)
            elif word_idx != previous_word_idx:
                label_str = word_labels[word_idx]
                aligned_labels.append(label2id[label_str])
            else:
                label_str = word_labels[word_idx]
                if label_str.startswith("B-"):
                    label_str = "I-" + label_str.split("-")[1]

                aligned_labels.append(label2id[label_str])

            previous_word_idx = word_idx
        # NEW LOGIC END

        all_input_ids.append(input_ids)
        all_labels.append(aligned_labels)

    return {"input_ids": all_input_ids, "labels": all_labels}

def test_tokenize_and_align_labels_sudachi(tokenizer, sudachi_tokenizer):
    # Test Case
    text = "田中さんは東京に行きました。"
    # Entities: 田中 (PERSON)
    examples = {
        "text": [text],
        "entities": [[{"span": (0, 2), "type": "PERSON"}]]
    }

    result = tokenize_and_align_labels_sudachi_func(examples, tokenizer, sudachi_tokenizer)

    print("Tokens:", tokenizer.convert_ids_to_tokens(result["input_ids"][0]))
    print("Labels:", result["labels"][0])

    # Expected: [-100, 1, 0, 0, 0, 0, 0, 0, 0, 0, -100]
    # 1 is B-PERSON
    assert result["labels"][0][1] == 1, "Expected B-PERSON at index 1"
    assert result["labels"][0][2] == 0, "Expected O at index 2"
    assert result["labels"][0][0] == -100, "Expected -100 at index 0"

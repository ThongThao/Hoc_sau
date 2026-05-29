import os
import re
import random
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# Download necessary NLTK data resources quietly
try:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    nltk.download('punkt', quiet=True)
except Exception as e:
    print(f"Warning: NLTK download failed, proceeding without lemmatization fallback. Error: {e}")

def clean_text(text):
    """
    Cleans the input text by removing HTML tags, URLs, and extra whitespaces.
    Preserves multilingual characters (like Vietnamese accents) and common punctuation.
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    
    # Clean up multiple whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Apply English lemmatizer if wordnet is available
    try:
        lemmatizer = WordNetLemmatizer()
        words = text.split()
        text = " ".join([lemmatizer.lemmatize(word) for word in words])
    except Exception:
        pass  # Fallback if nltk lemmatizer fails
        
    return text

# ==================== DATA AUGMENTATION MODULE (EDA) ====================

def get_synonyms(word):
    """
    Finds synonyms for a word using NLTK WordNet.
    """
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonym = lemma.name().replace('_', ' ').replace('-', ' ').lower()
            synonym = "".join([char for char in synonym if char.isalpha() or char.isspace()])
            synonyms.add(synonym)
    if word in synonyms:
        synonyms.remove(word)
    return list(synonyms)

def synonym_replacement(words, n=1):
    """
    Randomly replaces n words in the sentence with their synonyms.
    """
    new_words = words.copy()
    random_word_list = list(set([word for word in words if word.isalpha()]))
    random.shuffle(random_word_list)
    num_replaced = 0
    
    for random_word in random_word_list:
        synonyms = get_synonyms(random_word)
        if len(synonyms) >= 1:
            synonym = random.choice(synonyms)
            new_words = [synonym if word == random_word else word for word in new_words]
            num_replaced += 1
            if num_replaced >= n:
                break
                
    return new_words

def random_deletion(words, p=0.1):
    """
    Randomly deletes words from the list with probability p.
    """
    if len(words) <= 1:
        return words
        
    new_words = []
    for word in words:
        r = random.uniform(0, 1)
        if r > p:
            new_words.append(word)
            
    # If all words deleted, return one random word
    if len(new_words) == 0:
        new_words = [random.choice(words)]
        
    return new_words

def random_swap(words, n=1):
    """
    Randomly swaps the positions of two words in the sentence n times.
    """
    if len(words) <= 1:
        return words
        
    new_words = words.copy()
    for _ in range(n):
        idx1, idx2 = random.sample(range(len(new_words)), 2)
        new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
    return new_words

def augment_sentence(text, num_augments=1):
    """
    Applies EDA techniques to generate augmented sentences.
    """
    if not text:
        return []
        
    words = text.split()
    augmented_texts = []
    
    for _ in range(num_augments):
        aug_type = random.choice(['sr', 'rd', 'rs'])
        if aug_type == 'sr':
            # Synonym replacement (replace ~10% of words, min 1)
            n = max(1, int(len(words) * 0.1))
            aug_words = synonym_replacement(words, n)
        elif aug_type == 'rd':
            # Random deletion (10% probability)
            aug_words = random_deletion(words, p=0.1)
        else:
            # Random swap (1 swap)
            aug_words = random_swap(words, n=1)
            
        augmented_texts.append(" ".join(aug_words))
        
    return list(set(augmented_texts))

# ==================== DATA LOADING AND PREPROCESSING ====================

def load_fakenewsnet(dataset_dir):
    """
    Loads and combines FakeNewsNet CSV data from dataset/FakeNewsNet/
    """
    fnn_dir = os.path.join(dataset_dir, "FakeNewsNet")
    files = {
        "gossipcop_real.csv": 0,
        "gossipcop_fake.csv": 1,
        "politifact_real.csv": 0,
        "politifact_fake.csv": 1
    }
    
    df_list = []
    for file_name, label in files.items():
        file_path = os.path.join(fnn_dir, file_name)
        if os.path.exists(file_path):
            print(f"Loading FakeNewsNet: {file_name}...")
            df = pd.read_csv(file_path)
            df['text'] = df['title'].apply(clean_text)
            df['label'] = label
            df = df[['text', 'label', 'title']]
            df_list.append(df)
        else:
            print(f"Warning: FakeNewsNet file not found at {file_path}")
            
    if not df_list:
        print("Warning: Không tìm thấy tệp FakeNewsNet nào cục bộ.")
        return pd.DataFrame(columns=['text', 'label', 'title'])
        
    return pd.concat(df_list, ignore_index=True)

def load_liar_dataset(dataset_dir):
    """
    Loads LIAR dataset from local TSV files in dataset/Liar/
    """
    liar_dir = os.path.join(dataset_dir, "Liar")
    files = ["train.tsv", "valid.tsv", "test.tsv"]
    
    fake_labels = {"false", "barely-true", "pants-fire"}
    
    df_list = []
    for file_name in files:
        file_path = os.path.join(liar_dir, file_name)
        if os.path.exists(file_path):
            print(f"Loading LIAR: {file_name}...")
            # Column 1 is label, Column 2 is statement (text)
            df = pd.read_csv(file_path, sep='\t', header=None, usecols=[1, 2], names=['raw_label', 'raw_text'])
            
            # Map labels
            df['label'] = df['raw_label'].apply(lambda x: 1 if str(x).strip().lower() in fake_labels else 0)
            df['text'] = df['raw_text'].apply(clean_text)
            df['title'] = df['raw_text']
            
            df = df[['text', 'label', 'title']]
            df_list.append(df)
        else:
            print(f"Warning: LIAR file not found at {file_path}")
            
    if not df_list:
        print("Warning: Không tìm thấy tệp LIAR nào cục bộ.")
        return pd.DataFrame(columns=['text', 'label', 'title'])
        
    combined_liar = pd.concat(df_list, ignore_index=True)
    print(f"Loaded local LIAR dataset: {len(combined_liar)} samples.")
    return combined_liar

def split_data(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    """
    Performs stratified split on the dataset into Train, Val, and Test dataframes.
    """
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Splits must sum to 1.0"
    
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df, 
        test_size=temp_ratio, 
        stratify=df['label'].values, 
        random_state=random_seed
    )
    
    val_relative_ratio = val_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_relative_ratio),
        stratify=temp_df['label'].values,
        random_state=random_seed
    )
    
    return train_df, val_df, test_df

def get_class_weights(labels):
    """
    Computes class weights for cross-entropy loss to handle imbalance.
    """
    weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    return weights

def augment_training_data(train_df):
    """
    Augments the training data using EDA to balance class distribution and prevent overfitting.
    Applies synonym replacement, deletion, or swapping ONLY to the Fake news samples (minority class).
    """
    print("\nBắt đầu chạy Tăng cường dữ liệu (Data Augmentation - EDA) cho tập Train...")
    
    real_samples = train_df[train_df['label'] == 0]
    fake_samples = train_df[train_df['label'] == 1]
    
    imbalance_diff = len(real_samples) - len(fake_samples)
    
    if imbalance_diff <= 0:
        print("Tập dữ liệu đã cân bằng, không cần chạy tăng cường lớp thiểu số.")
        return train_df
        
    print(f"Số lượng Real: {len(real_samples)} | Fake: {len(fake_samples)} (Chênh lệch: {imbalance_diff})")
    print(f"Tiến hành sinh thêm {imbalance_diff} mẫu tăng cường (augmented samples) cho lớp Fake...")
    
    augmented_list = []
    fake_texts = fake_samples['text'].values
    fake_titles = fake_samples['title'].values
    
    for i in range(imbalance_diff):
        idx = random.randint(0, len(fake_texts) - 1)
        text = fake_texts[idx]
        title = fake_titles[idx]
        
        aug_texts = augment_sentence(text, num_augments=1)
        aug_text = aug_texts[0] if aug_texts else text
        
        augmented_list.append({
            'text': aug_text,
            'label': 1,
            'title': f"[AUG] {title}"
        })
        
    augmented_df = pd.DataFrame(augmented_list)
    balanced_train_df = pd.concat([train_df, augmented_df], ignore_index=True)
    
    print(f"Tăng cường hoàn tất. Kích thước tập Train mới: {len(balanced_train_df)}")
    print(f"Phân bố lớp tập Train mới:\n{balanced_train_df['label'].value_counts()}")
    
    return balanced_train_df

def main():
    parser = argparse.ArgumentParser(description="Tiền xử lý, gộp FakeNewsNet + LIAR cục bộ và chạy Tăng cường dữ liệu")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Thư mục chứa các thư mục con dataset (FakeNewsNet, Liar)")
    parser.add_argument("--output_dir", type=str, default="data_result", help="Thư mục để lưu các file đã xử lý")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--augment", type=bool, default=True, help="Có kích hoạt Data Augmentation tập Train hay không")
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    if args.dataset_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        args.dataset_dir = os.path.join(os.path.dirname(script_dir), "dataset")
        
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load datasets locally
    df_fnn = load_fakenewsnet(args.dataset_dir)
    df_liar = load_liar_dataset(args.dataset_dir)
    
    # Combine datasets
    dfs = []
    if not df_fnn.empty:
        dfs.append(df_fnn)
    if not df_liar.empty:
        dfs.append(df_liar)
        
    if not dfs:
        raise ValueError("Không tìm thấy dữ liệu nào ở cả hai thư mục FakeNewsNet và Liar để xử lý!")
        
    combined_df = pd.concat(dfs, ignore_index=True)
    combined_df = combined_df[combined_df['text'] != '']
    print(f"\nTổng dung lượng tập dữ liệu gộp: {len(combined_df)}")
    print(f"Phân bổ lớp tổng hợp:\n{combined_df['label'].value_counts()}")
    
    # 2. Train/Val/Test Split (Stratified 70/15/15)
    train_df, val_df, test_df = split_data(combined_df, random_seed=args.seed)
    
    # 3. Apply Data Augmentation on Training Set ONLY
    if args.augment:
        train_df = augment_training_data(train_df)
        
    # Save to CSV files
    train_path = os.path.join(args.output_dir, "train.csv")
    val_path = os.path.join(args.output_dir, "val.csv")
    test_path = os.path.join(args.output_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"\nĐã lưu các tập dữ liệu thành công vào '{args.output_dir}':")
    print(f"  - Train (đã tăng cường): {train_path} ({len(train_df)} samples)")
    print(f"  - Val (nguyên bản):      {val_path} ({len(val_df)} samples)")
    print(f"  - Test (nguyên bản):     {test_path} ({len(test_df)} samples)")
    
    # Compute class weights on train_df
    weights = get_class_weights(train_df['label'].values)
    print(f"Trọng số lớp (Class weights) trên tập Train mới: {weights}")
    print("Mọi khâu tiền xử lý cục bộ, gộp LIAR và tăng cường dữ liệu đã hoàn tất thành công!")

if __name__ == "__main__":
    main()

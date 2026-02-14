import pandas as pd
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import json

#Data Load

def load_customer_data(file_path):
    df = pd.read_csv(file_path)
    return df

# NLP PIPELINE (spaCy + BERT)

# spaCy modelini uploadla
nlp = spacy.load('en_core_web_sm')

# BERT tabanlı embedding modeli
bert_model = SentenceTransformer('all-MiniLM-L6-v2')

def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    return ' '.join(tokens)

def get_embeddings(text_list):
    return bert_model.encode(text_list)

#semantik benzerlik

def compute_similarity(embeddings):
    sim_matrix = cosine_similarity(embeddings)
    return sim_matrix

#referans musteri tespiti
def identify_reference_customers(df, threshold=0.8):
    df['processed_text'] = df['customer_text'].apply(preprocess_text)
    embeddings = get_embeddings(df['processed_text'].tolist())
    sim_matrix = compute_similarity(embeddings)

    # Basit örnek: referans müşteri potansiyeli yüksek olanları işaretle
    ref_flags = []
    for idx, row in enumerate(sim_matrix):
        if any(row > threshold) and sum(row > threshold) > 1:
            ref_flags.append(True)
        else:
            ref_flags.append(False)
    df['is_reference'] = ref_flags
    return df

#CRM entegration
def push_to_crm(df, api_url, api_key):
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}'
    }
    data = df.to_dict(orient='records')
    response = requests.post(api_url, headers=headers, data=json.dumps(data))
    if response.status_code == 200:
        print("Veri CRM sistemine başarıyla gönderildi!")
    else:
        print(f"Hata: {response.status_code} - {response.text}")

#main 
if __name__ == "__main__":
    # data load
    customer_df = load_customer_data('customer_texts.csv')

    # referans musteri tespiti
    customer_df = identify_reference_customers(customer_df, threshold=0.85)

    # crm load //parametreler değişitrilir her data için
    API_URL = 'https://your-crm-system.com/api/customers'
    API_KEY = 'YOUR_API_KEY'

    push_to_crm(customer_df, API_URL, API_KEY)

    print("Referans müşteri pipeline tamamlandı!")

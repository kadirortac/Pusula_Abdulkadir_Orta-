from collections import Counter
import pandas as pd
import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from unidecode import unidecode
import json
import os

# ---------------------------
# 0) ID Sütunu Temizleyici
# ---------------------------
class IDDropper(BaseEstimator, TransformerMixin):
    def __init__(self, columns=['HastaNo']):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=self.columns, errors='ignore')

# ---------------------------
# 1) Sayısal Sütun Dönüştürücü
# ---------------------------
class NumericConverter(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        for col in self.columns:
            df[col] = df[col].astype(str).apply(lambda x: re.sub(r'[^0-9\.]', '', x))
            df[col] = pd.to_numeric(df[col], errors='coerce')
        return df


# ---------------------------
# 2) Tekrarlayan Satır Temizleyici
# ---------------------------
class DuplicateDropper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop_duplicates()


# ---------------------------
# 3) Eksik Değer Doldurucu + One-Hot
# ---------------------------
class MissingValueImputer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.categorical_cols = ['KanGrubu', 'Cinsiyet', 'Bolum', 'Uyruk']

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        df['KanGrubu'] = df['KanGrubu'].fillna(df['KanGrubu'].mode()[0])
        df['Cinsiyet'] = df['Cinsiyet'].fillna('Bilinmiyor')
        df['Bolum'] = df['Bolum'].fillna('Bilinmiyor')
        df['Uyruk'] = df['Uyruk'].fillna('Bilinmiyor')

        dummies = pd.get_dummies(df[self.categorical_cols], dtype=int)
        df = df.drop(self.categorical_cols, axis=1)
        df = pd.concat([df, dummies], axis=1)
        return df


# ---------------------------
# 4) Sayısal Ölçekleyici
# ---------------------------
class NumericalScaler(BaseEstimator, TransformerMixin):
    def __init__(self, columns=['Yas', 'TedaviSuresi', 'UygulamaSuresi']):
        self.columns = columns
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        self.scaler.fit(X[self.columns])
        return self

    def transform(self, X):
        df = X.copy()
        scaled_data = self.scaler.transform(df[self.columns])
        df[self.columns] = scaled_data
        return df


# ---------------------------
# 5) Çoklu Etiketli Sütun Dönüştürücü
# ---------------------------
class MultiLabelCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, columns, min_freq=2):
        self.columns = columns
        self.min_freq = min_freq

    def _normalize(self, x):
        if pd.isnull(x):
            return ['bilinmiyor']
        x = unidecode(x.lower())
        x = re.sub(r'[^a-z0-9çğıöşü,\s]', '', x)
        x = re.sub(r'\s+', ' ', x).strip()
        return [i.strip() for i in x.split(',') if i.strip()]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        for column in self.columns:
            df[column + '_clean'] = df[column].apply(self._normalize)
            all_labels = [label for sublist in df[column + '_clean'] for label in sublist]
            freq = pd.Series(all_labels).value_counts()
            valid_labels = set(freq[freq >= self.min_freq].index)

            df[column + '_clean'] = df[column + '_clean'].apply(
                lambda lst: [x if x in valid_labels else 'diger' for x in lst]
            )
            final_labels = sorted(set([label for sublist in df[column + '_clean'] for label in sublist]))
            for label in final_labels:
                df[f"{column}_{label}"] = df[column + '_clean'].apply(lambda x: 1 if label in x else 0)

            df = df.drop(columns=[column, column + '_clean'])
        return df


# ---------------------------
# 6) Tedavi Adı İşleyici
# ---------------------------
class TreatmentProcessor(BaseEstimator, TransformerMixin):
    def __init__(self, column='TedaviAdi', min_freq=5):
        self.column = column
        self.min_freq = min_freq

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        df[self.column] = df[self.column].astype(str).str.lower().apply(unidecode)
        all_treatments = []
        for val in df[self.column]:
            parts = re.split(r'[,+-]', val)
            all_treatments.extend([p.strip() for p in parts if p.strip()])
        freq = Counter(all_treatments)
        valid_treatments = {t for t, f in freq.items() if f >= self.min_freq}
        for t in valid_treatments:
            col_name = 'TedaviAdi_' + re.sub(r'\W+', '_', t)
            df[col_name] = df[self.column].apply(lambda x: int(t in x))
        return df.drop(columns=[self.column])


# ---------------------------
# 7) Tanılar Kodlayıcı
# ---------------------------
class DiagnosisEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, column='Tanilar', json_file=None):
        self.column = column
        if json_file is None:
            json_file = os.path.join(os.path.dirname(__file__), '..', 'data', 'tanilar.json')
        with open(json_file, 'r', encoding='utf-8') as f:
            self.tani_gruplari = json.load(f)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        encoding_map = {}
        for main_group, subgroup_data in self.tani_gruplari.items():
            if isinstance(subgroup_data, dict):
                for subgroup, diagnoses in subgroup_data.items():
                    for diagnosis in diagnoses:
                        encoding_map[diagnosis] = main_group
            elif isinstance(subgroup_data, list):
                for diagnosis in subgroup_data:
                    encoding_map[diagnosis] = main_group

        df['Kodlanmış_Tanı'] = df[self.column].apply(lambda x: encoding_map.get(x, 'Bilinmiyor'))
        df = df.drop(columns=[self.column])
        df = pd.get_dummies(df, columns=['Kodlanmış_Tanı'])
        return df

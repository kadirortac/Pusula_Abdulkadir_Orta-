import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline

from src.data_preprocessing import (
    IDDropper,
    NumericConverter,
    DuplicateDropper,
    MissingValueImputer,
    NumericalScaler,
    MultiLabelCleaner,
    TreatmentProcessor,
    DiagnosisEncoder
)

def main():
    print("Veri işleme pipeline'ı başlatılıyor...")

    # Veri yükleme
    try:
        df = pd.read_excel('data/data.xlsx')
    except FileNotFoundError:
        print("Hata: 'data.xlsx' bulunamadı!")
        return

    # Pipeline tanımı
    pipeline = Pipeline([
        ("drop_id", IDDropper(columns=['HastaNo'])),
        ("numeric_converter", NumericConverter(columns=['TedaviSuresi', 'UygulamaSuresi'])),
        ("drop_duplicates", DuplicateDropper()),
        ("multilabel_cleaner", MultiLabelCleaner(columns=['KronikHastalik', 'Alerji', 'UygulamaYerleri'])),
        ("diagnosis_encoder", DiagnosisEncoder(column='Tanilar')),
        ("treatment_processor", TreatmentProcessor(column='TedaviAdi')),
        ("missing_imputer", MissingValueImputer()),
        ("scaler", NumericalScaler(columns=['Yas', 'TedaviSuresi', 'UygulamaSuresi']))
    ])

    # Pipeline çalıştır
    df_processed = pipeline.fit_transform(df)

    print("\n--- İşlemler Tamamlandı ---")
    print("İşlenen DataFrame boyutu:", df_processed.shape)
    print("İşlenen DataFrame'in ilk 5 satırı:", df_processed.head())


if __name__ == "__main__":
    main()

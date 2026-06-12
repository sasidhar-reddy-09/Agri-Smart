import pandas as pd
import numpy as np

np.random.seed(42)

crops = {
    'rice':         (80, 40, 40, 25, 82, 6.5, 200),
    'maize':        (40, 60, 20, 22, 65, 6.0, 85),
    'chickpea':     (40, 67, 80, 18, 17, 7.0, 80),
    'kidneybeans':  (20, 67, 20, 20, 22, 5.7, 105),
    'pigeonpeas':   (20, 67, 20, 27, 49, 5.8, 149),
    'mothbeans':    (20, 45, 20, 28, 53, 6.9, 51),
    'mungbean':     (20, 47, 20, 28, 86, 6.6, 48),
    'blackgram':    (40, 67, 19, 30, 66, 6.9, 68),
    'lentil':       (18, 67, 19, 24, 65, 6.9, 46),
    'pomegranate':  (18, 18, 40, 22, 90, 6.5, 107),
    'banana':       (100,82, 50, 27, 80, 5.9, 105),
    'mango':        (20, 18, 27, 31, 50, 5.7, 94),
    'grapes':       (23, 132,200,24, 82, 6.0, 69),
    'watermelon':   (99, 17, 50, 25, 85, 6.5, 50),
    'muskmelon':    (100,17, 50, 28, 92, 6.5, 25),
    'apple':        (21, 134,199,22, 92, 5.9, 112),
    'orange':       (20, 16, 10, 22, 92, 7.0, 110),
    'papaya':       (49, 59, 50, 33, 92, 6.7, 143),
    'coconut':      (22, 16, 30, 27, 94, 5.9, 175),
    'cotton':       (117,46, 19, 24, 80, 6.9, 80),
    'jute':         (78, 46, 40, 25, 80, 6.5, 175),
    'coffee':       (101,28, 29, 25, 58, 6.8, 158),
}

rows = []
for crop, (n, p, k, temp, hum, ph, rain) in crops.items():
    for _ in range(100):
        rows.append({
            'N':           max(0, int(np.random.normal(n,    n*0.1))),
            'P':           max(0, int(np.random.normal(p,    p*0.1))),
            'K':           max(0, int(np.random.normal(k,    k*0.1))),
            'temperature': round(np.random.normal(temp, 2),   2),
            'humidity':    round(np.random.normal(hum,  5),   2),
            'ph':          round(np.random.normal(ph,   0.3), 2),
            'rainfall':    round(np.random.normal(rain, rain*0.1), 2),
            'label':       crop
        })

df = pd.DataFrame(rows)
df['humidity'] = df['humidity'].clip(0, 100)
df['ph']       = df['ph'].clip(0, 14)
df.to_csv('dataset/Crop_recommendation.csv', index=False)
print(f"Dataset created: {len(df)} rows, {df['label'].nunique()} crops")
print(df.head())

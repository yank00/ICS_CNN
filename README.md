# Багатокритеріальна оптимізація ресурсоефективної CNN алгоритмом Improved Cuckoo Search

Задача: класифікація дефектів металевої поверхні (6 класів) мережею, яка водночас точна і мала (для слабкого
пристрою на виробничій лінії). Архітектуру мережі підбирає алгоритм Improved Cuckoo Search (ICS) за двома
критеріями: похибка класифікації та кількість операцій (MACs).

## Структура

```
1_generate_raw_data.py   генерація сирого датасету SynthSteel-6-raw (з навмисними проблемами в даних)
2_convert_neu.py         підготовка реального датасету NEU-CLS
3_eda.ipynb              розвідувальний аналіз сирих даних
4_prepare_data.py        очистка даних -> data/SynthSteel-6
5_tune_training.py       підбір налаштувань швидкого навчання кандидатів
6_search.py              пошук архітектури (ICS) і порівняння з CS та випадковим пошуком
7_final_train.py         повне навчання знайдених мереж і тест на SynthSteel-6 та NEU-CLS
app.py                   застосунок для класифікації зображень
check_setup.py           перевірка середовища

src/
  search_space.py        кодування архітектури вектором з 28 чисел
  resources.py           підрахунок параметрів, MACs, пам'яті без навчання
  pareto.py              Парето-домінування, crowding distance, гіпероб'єм
  cuckoo.py              ICS, класичний CS, випадковий пошук
  model.py               блоки ConvBlock / DSConvBlock / MBConvBlock / SEBlock і модель
  data.py                Dataset і DataLoader
  train.py               цикл навчання, метрики, криві навчання
  storage.py             база результатів (SQLite, схема «зірка»)
  experiment.py          запуск пошуку і фінального навчання
  analysis.py            запити до бази і графіки
  synthetic.py, raw_data.py, features.py, gradcam.py
```

## Встановлення

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python check_setup.py
```

## Запуск

```
python 1_generate_raw_data.py
python 4_prepare_data.py
python 6_search.py --compare --seeds 5
python 7_final_train.py --run 14 --dataset synth
python 7_final_train.py --run 14 --dataset neu
python -m streamlit run app.py
```

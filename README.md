# Багатокритеріальна оптимізація ресурсоефективної CNN алгоритмом Improved Cuckoo Search

Задача: класифікація дефектів металевої поверхні (6 класів) мережею, яка водночас точна і мала (для слабкого
пристрою на виробничій лінії). Архітектуру мережі підбирає алгоритм Improved Cuckoo Search (ICS) за двома
критеріями: похибка класифікації та кількість операцій (MACs).

## Структура

```
1_generate_raw_data.py   генерація сирого датасету SynthSteel-6-raw (з навмисними проблемами в даних)
2_convert_neu.py         підготовка реального датасету NEU-CLS
3_eda.ipynb              розвідувальний аналіз сирих даних
4_prepare_data.py        очистка даних (розбиття до очистки) -> data/SynthSteel-6 + відкладена вибірка
4b_cleaning_effect.py    чи допомагає очистка: одна CNN, train з очисткою і без, ті самі тестові кадри
5_tune_training.py       підбір налаштувань швидкого навчання кандидатів
6_search.py              пошук: ICS, CS, Random, Random-MACs, NSGA-II + абляції ICS, парні повтори
7_final_train.py         фіналісти кожного методу + DS-CNN і MobileNetV3-Small, вибір за validation,
                         метрики на відкладеній вибірці та NEU-CLS, вимір розгортання (INT8, пам'ять, затримка)
app.py                   застосунок для класифікації зображень
check_setup.py           перевірка середовища

src/
  search_space.py        кодування архітектури вектором з 28 чисел
  resources.py           підрахунок параметрів, MACs, пам'яті без навчання
  pareto.py              Парето-домінування, crowding distance, гіпероб'єм
  cuckoo.py              ICS, класичний CS, випадковий пошук, Random-MACs, NSGA-II, абляції ICS
  baselines.py           DS-CNN, MobileNetV3-Small, підрахунок MACs будь-якої моделі
  deploy.py              INT8-квантування ваг, розмір файлу, пам'ять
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
python 1_generate_raw_data.py --out data/raw/SynthSteel-6-holdout --seed 7 --scale 0.5
python 4_prepare_data.py
python 4b_cleaning_effect.py
python 6_search.py --compare --seeds 6 --workers 6 --threads 2
python 7_final_train.py --experiment <назва з кроку 6> --workers 4 --threads 2
python -m streamlit run app.py
```

## Правила, зафіксовані до експерименту

- Порівняння пошуку: однаковий простір і бюджет (60 навчених мереж), 6 парних повторів (seed 0-5).
  Основна метрика - площа під кривою гіпероб'єму (AUC HV), тест - однобічний Вілкоксон для пар.
- Вибір моделі: ліміт 10 млн MACs і 500 тис. параметрів; 3 фіналісти на метод за proxy val bacc;
  архітектура - за середньою val bacc трьох seed, чекпойнт - найкраща епоха й seed за val bacc.
- Фінальні метрики - лише на новій відкладеній вибірці (SynthSteel-6) і тесті NEU-CLS.
- На NEU-CLS переноситься лише архітектура, ваги навчаються з нуля.

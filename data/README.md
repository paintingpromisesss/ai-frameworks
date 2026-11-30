# Данные

- [`wholesale.csv`](wholesale.csv): [Wholesale Customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers), UCI (CC BY 4.0). Используется исходный `data.csv` из UCI, 440 покупателей. Цель `Channel`: 1 = Horeca (отели, рестораны, кафе), 2 = Retail. `Region` и шесть годовых категорий расходов доступны как признаки.
- [`sgemm.csv`](sgemm.csv): [SGEMM GPU kernel performance](https://archive.ics.uci.edu/dataset/440/sgemm+gpu+kernel+performance), Enrique G. Paredes и Rafael Ballester-Ripoll, UCI (CC BY 4.0). Из 241 600 уникальных конфигураций случайно отобрал 3 000, чтобы провести эксперименты на CPU. Для каждой конфигурации цель равна среднему времени четырёх прогонов в миллисекундах. Отдельные замеры не входят в признаки. Разбиение на обучение и тест делаю по конфигурациям, а не по замерам. Связанная работа: [Sobol Tensor Trains for Global Sensitivity Analysis](https://arxiv.org/abs/1712.00233).

Чтобы восстановить подвыборку, распакуйте `sgemm_product.csv` из [архива UCI](https://archive.ics.uci.edu/static/public/440/sgemm+gpu+kernel+performance.zip) и выполните в pandas:

```python
data = pd.read_csv('sgemm_product.csv')
data.sample(n=3000, random_state=20).sort_index().to_csv('data/sgemm.csv', index=False)
```

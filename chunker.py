import pandas as pd
from typing import Iterator


def chunk_dataframe_by_date(
        df: pd.DataFrame,
        min_chunk_size: int,
        date_column: str = 'dt'
) -> Iterator[pd.DataFrame]:
    """
    Разбиваем dataframe по датам на чанки

    Аргумента:
    df - pandas Dataframe
    min_chunk_size - минимальный размер чанка (есть проверка на >= 1)
    date_column - колонка с датой
    """

    # Валидация
    if min_chunk_size < 1:
        raise ValueError(f"min_chunk_size must be >= 1, got {min_chunk_size}")

    if df.empty:
        raise ValueError("DataFrame must not be empty")

    if date_column not in df.columns:
        raise ValueError(f"Column '{date_column}' not found in DataFrame")

    # Группируем по датам за O(n)
    grouped = df.groupby(date_column, sort=False)

    chunk_start_idx = 0
    current_size = 0

    # Проходимся циклом по группам дат
    for _, group in grouped:
        group_size = len(group)
        potential_size = current_size + group_size

        # Когда набрали нужный размер — отдаем чанк
        if potential_size >= min_chunk_size:
            chunk_end_idx = chunk_start_idx + potential_size
            yield df.iloc[chunk_start_idx:chunk_end_idx].copy()

            # Начинаем новый чанк
            chunk_start_idx = chunk_end_idx
            current_size = 0

        else:
            # Накапливаем дату для следующего чанка
            current_size = potential_size

    # Последний чанк (если остался)
    if current_size > 0:
        yield df.iloc[chunk_start_idx:].copy()


# Демонстрация сценариев работы
if __name__ == "__main__":
    print("ДЕМОНСТРАЦИЯ СЦЕНАРИЕВ РАБОТЫ CHUNKER")
    print("\n")
    # 1: Равномерное распределение
    print("=" * 70)
    print("1: Равномерное распределение дат")

    dfs = pd.date_range("2023-01-01 00:00:00", "2023-01-01 00:00:05", freq="s")
    df1 = pd.DataFrame({"dt": dfs.repeat(3)})

    print(f"\nВсего строк: {len(df1)}")
    print(f"\nРаспределение по датам:")
    print(df1.groupby('dt').size().to_string())

    print("\n--- Чанки с min_size=2 ---")
    for i, chunk in enumerate(chunk_dataframe_by_date(df1, min_chunk_size=2), 1):
        unique_dates = chunk['dt'].dt.strftime('%H:%M:%S').unique()
        print(f"Чанк {i}: размер={len(chunk):2d}, даты={list(unique_dates)}")

    print("\n--- Чанки с min_size=5 ---")
    for i, chunk in enumerate(chunk_dataframe_by_date(df1, min_chunk_size=5), 1):
        unique_dates = chunk['dt'].dt.strftime('%H:%M:%S').unique()
        print(f"Чанк {i}: размер={len(chunk):2d}, даты={list(unique_dates)}")

    # 2: Одна большая дата
    print("=" * 70)
    print("\n2: Одна дата с большим количеством строк")

    df2 = pd.DataFrame({
        'dt': pd.to_datetime(
            ['2023-01-01 00:00:00'] * 2 +  # 2 строки
            ['2023-01-01 00:00:01'] * 15 +  # 15 строк
            ['2023-01-01 00:00:02'] * 2  # 2 строки
        )
    })

    print(f"\nВсего строк: {len(df2)}")
    print(f"\nРаспределение по датам:")
    print(df2.groupby('dt').size().to_string())

    print("\n--- Чанки с min_size=5 ---")
    for i, chunk in enumerate(chunk_dataframe_by_date(df2, min_chunk_size=5), 1):
        unique_dates = chunk['dt'].dt.strftime('%H:%M:%S').unique()
        print(f"Чанк {i}: размер={len(chunk):2d}, даты={list(unique_dates)}")

    print("\nДата 2023-01-01 00:00:01 (15 строк) попала в один чанк целиком, т.к. есть гарантия, что одна дата не разбивается.")

    # 3: Экстремальный перевес
    print("=" * 70)
    print("\n3: Экстремальный перевес одной даты")

    df3 = pd.DataFrame({
        'dt': pd.to_datetime(
        ['2023-01-01 00:00:00'] * 3 +
        ['2023-01-01 00:00:01'] * 100 +    # 100 строк
        ['2023-01-01 00:00:02'] * 3 +
        ['2023-01-01 00:00:03'] * 3
    )
    })

    print(f"\nВсего строк: {len(df3)}")
    print(f"\nРаспределение по датам:")
    print(df3.groupby('dt').size().to_string())

    print("\n--- Чанки с min_size=10 ---")
    for i, chunk in enumerate(chunk_dataframe_by_date(df3, min_chunk_size=10), 1):
        unique_dates = chunk['dt'].dt.strftime('%H:%M:%S').unique()
        size_percent = (len(chunk) / len(df3)) * 100
        print(f"Чанк {i}: размер={len(chunk):3d}, даты={list(unique_dates)}")

    print("\nДата 2023-01-01 00:00:01 (100 строк) попала в один чанк целиком, т.к. есть гарантия, что одна дата не разбивается.")

    # 4: Накопление маленьких дат
    print("=" * 70)
    print("\n4: Накопление маленьких дат до min_size")

    df4 = pd.DataFrame({
        'dt': pd.to_datetime([
            '2023-01-01 00:00:00',
            '2023-01-01 00:00:01',
            '2023-01-01 00:00:02',
            '2023-01-01 00:00:03',
            '2023-01-01 00:00:04',
            '2023-01-01 00:00:05',
        ])
    })

    print(f"\nВсего строк: {len(df4)}")
    print(f"\nРаспределение по датам:")
    print(df4.groupby('dt').size().to_string())

    print("\n--- Чанки с min_size=3 ---")
    for i, chunk in enumerate(chunk_dataframe_by_date(df4, min_chunk_size=3), 1):
        unique_dates = chunk['dt'].dt.strftime('%H:%M:%S').unique()
        print(f"Чанк {i}: размер={len(chunk):2d}, даты={list(unique_dates)}")

    print("\nДаты накапливаются: 01+02+03=3, 04+05+06=3")

    # 5: Смешанное распределение
    print("=" * 70)
    print("\n5: Смешанное распределение")
    df5 = pd.DataFrame({
        'dt': pd.to_datetime(
            ['2023-01-01 00:00:00'] * 2 +
            ['2023-01-01 00:00:01'] * 7 +
            ['2023-01-01 00:00:02'] * 1 +
            ['2023-01-01 00:00:03'] * 12 +
            ['2023-01-01 00:00:04'] * 3 +
            ['2023-01-01 00:00:05'] * 2
        )
    })

    print(f"\nВсего строк: {len(df5)}")
    print(f"\nРаспределение по датам:")

    print("\n--- Чанки с min_size=5 ---")
    for i, chunk in enumerate(chunk_dataframe_by_date(df5, min_chunk_size=5), 1):
        unique_dates = chunk['dt'].dt.strftime('%H:%M:%S').unique()
        print(f"Чанк {i}: размер={len(chunk):2d}, даты={list(unique_dates)}")

    print("\nДаты накапливаются: 01+02=2, 03+04=2, 05+06=2")

    # 6: Последний маленький чанк
    print("=" * 70)
    print("\n6: Последний чанк меньше min_size")

    df6 = pd.DataFrame({
        'dt': pd.to_datetime(
            ['2023-01-01 00:00:00'] * 10 +
            ['2023-01-01 00:00:01'] * 2
        )
    })

    print(f"\nВсего строк: {len(df6)}")
    print(f"\nРаспределение по датам:")
    print(df6.groupby('dt').size().to_string())

    print("\n--- Чанки с min_size=5 ---")
    for i, chunk in enumerate(chunk_dataframe_by_date(df6, min_chunk_size=5), 1):
        unique_dates = chunk['dt'].dt.strftime('%H:%M:%S').unique()
        is_last = " (последний)" if i == 2 else ""
        print(f"Чанк {i}: размер={len(chunk):2d}, даты={list(unique_dates)}{is_last}")

    print("\nПоследний чанк может быть < min_size")

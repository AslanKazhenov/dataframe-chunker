import pandas as pd
import pytest
from chunker import chunk_dataframe_by_date


class TestChunkDataframe:

    @pytest.fixture
    def sample_df(self):
        """Тестовый DataFrame из задания"""
        dfs = pd.date_range("2023-01-01 00:00:00", "2023-01-01 00:00:05", freq="s")
        return pd.DataFrame({"dt": dfs.repeat(3)})  # 6 дат по 3 строки (00:00, 00:01, 00:02, 00:03, 00:04, 00:05)

    @staticmethod
    def _assert_no_date_overlap(chunks):
        """
        Проверка отсутствия пересечений дат между чанками
        """
        all_dates = set()
        for chunk in chunks:
            chunk_dates = set(chunk['dt'].unique())
            overlap = all_dates & chunk_dates
            assert not overlap, f"Found overlapping dates: {overlap}"
            all_dates.update(chunk_dates)

    def test_example_case_min_chunk_size_2(self, sample_df):
        """
        Пример из задания: min_size=2
        Ответ: 6 чанков по 3 строки
        """
        chunks = list(chunk_dataframe_by_date(sample_df, min_chunk_size=2))

        assert len(chunks) == 6

        # Все чанки >= min_size
        for chunk in chunks:  # Вообще, как вариант тут должно быть chunks[:-1], т.к. последний чанк может быть < min_size
            assert len(chunk) >= 2

        # Проверяем что даты не пересекаются
        self._assert_no_date_overlap(chunks)

    def test_example_case_min_chunk_size_4(self, sample_df):
        """
        Пример из задания: min_size=4
        Ответ: 3 чанка по 6 строк
        """
        chunks = list(chunk_dataframe_by_date(sample_df, min_chunk_size=4))

        assert len(chunks) == 3

        for chunk in chunks:
            assert len(chunk) == 6
            assert len(chunk) >= 4

        self._assert_no_date_overlap(chunks)

    def test_example_case_min_chunk_large_size(self, sample_df):
        """
        min_size=20 (больше любого чанка)
        Ответ: весь фрейм в одном чанке
        """
        chunks = list(chunk_dataframe_by_date(sample_df, min_chunk_size=20))

        assert len(chunks) == 1
        assert len(chunks[0]) == len(sample_df)

    def test_uneven_date_distribution(self):
        """
        Тест с неравномерным распределением дат.
        """
        timestamps = (
                ['2023-01-01 00:00:01'] * 2 +
                ['2023-01-01 00:00:02'] * 3 +
                ['2023-01-01 00:00:03'] * 1
        )
        df = pd.DataFrame({'dt': pd.to_datetime(timestamps)})

        chunks = list(chunk_dataframe_by_date(df, min_chunk_size=2))

        assert len(chunks) == 3
        assert len(chunks[0]) == 2  # >= 2 ✓
        assert len(chunks[1]) == 3  # >= 2 ✓
        assert len(chunks[2]) == 1  # < 2, но это последний чанк ✓

        self._assert_no_date_overlap(chunks)

    def test_accumulation_logic(self):
        """
        Проверяем правильность накопления временных меток.
        """
        timestamps = [
            '2023-01-01 00:00:01',
            '2023-01-01 00:00:02',
            '2023-01-01 00:00:03',
            '2023-01-01 00:00:04'
        ]
        df = pd.DataFrame({'dt': pd.to_datetime(timestamps)})

        chunks = list(chunk_dataframe_by_date(df, min_chunk_size=2))

        assert len(chunks) == 2
        assert len(chunks[0]) == 2
        assert len(chunks[1]) == 2

        # Проверяем содержимое по секундам
        assert chunks[0]['dt'].dt.second.tolist() == [1, 2]
        assert chunks[1]['dt'].dt.second.tolist() == [3, 4]

    def test_single_timestamp(self):
        """DataFrame с одной временной меткой"""
        df = pd.DataFrame({
            'dt': pd.to_datetime(['2023-01-01 00:00:01'] * 5)
        })
        chunks = list(chunk_dataframe_by_date(df, min_chunk_size=3))

        assert len(chunks) == 1
        assert len(chunks[0]) == 5

    def test_last_chunk_can_be_smaller(self):
        """
        Последний чанк может быть меньше min_chunk_size.
        """
        timestamps = (
                ['2023-01-01 00:00:01'] * 5 +
                ['2023-01-01 00:00:02'] * 2
        )
        df = pd.DataFrame({'dt': pd.to_datetime(timestamps)})

        chunks = list(chunk_dataframe_by_date(df, min_chunk_size=3))

        assert len(chunks) == 2
        assert len(chunks[0]) == 5  # >= 3
        assert len(chunks[1]) == 2  # < 3, но последний

    def test_multiple_timestamps_accumulate(self):
        """
        Несколько маленьких временных меток накапливаются.
        """
        timestamps = (
                ['2023-01-01 00:00:01'] * 1 +
                ['2023-01-01 00:00:02'] * 1 +
                ['2023-01-01 00:00:03'] * 1 +
                ['2023-01-01 00:00:04'] * 2
        )
        df = pd.DataFrame({'dt': pd.to_datetime(timestamps)})

        chunks = list(chunk_dataframe_by_date(df, min_chunk_size=3))

        assert len(chunks) == 2
        assert len(chunks[0]) == 3
        assert len(chunks[1]) == 2

        # Проверяем что первый чанк содержит первые 3 временные метки
        assert chunks[0]['dt'].dt.second.unique().tolist() == [1, 2, 3]

    def test_invalid_min_size_zero(self, sample_df):
        """Невалидный размер: 0"""
        with pytest.raises(ValueError, match="min_chunk_size must be >= 1"):
            list(chunk_dataframe_by_date(sample_df, min_chunk_size=0))

    def test_empty_dataframe(self):
        """Пустой DataFrame"""
        df = pd.DataFrame({'dt': pd.to_datetime([])})

        with pytest.raises(ValueError, match="DataFrame must not be empty"):
            list(chunk_dataframe_by_date(df, min_chunk_size=1))

    def test_missing_column(self, sample_df):
        """Несуществующая колонка"""
        with pytest.raises(ValueError, match="not found in DataFrame"):
            list(chunk_dataframe_by_date(sample_df, min_chunk_size=1, date_column='missing'))

    def test_preserves_all_rows(self, sample_df):
        """Все строки сохранены после разбиения"""
        chunks = list(chunk_dataframe_by_date(sample_df, min_chunk_size=5))
        total_rows = sum(len(chunk) for chunk in chunks)

        assert total_rows == len(sample_df)

    def test_preserves_row_order(self):
        """Порядок строк сохраняется после разбиения"""
        timestamps = (
                ['2023-01-01 00:00:01'] * 2 +
                ['2023-01-01 00:00:02'] * 3
        )
        df = pd.DataFrame({
            'dt': pd.to_datetime(timestamps),
            'value': [1, 2, 3, 4, 5]
        })

        chunks = list(chunk_dataframe_by_date(df, min_chunk_size=3))

        # Все значения должны идти по порядку
        all_values = []
        for chunk in chunks:
            all_values.extend(chunk['value'].tolist())

        assert all_values == [1, 2, 3, 4, 5]
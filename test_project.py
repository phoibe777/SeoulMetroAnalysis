"""원본 데이터와 분석 지표가 올바르게 계산되는지 확인하는 간단한 테스트."""
import unittest

from main import DEFAULT_DATA, load_data, make_daily_table, summarize_stations, compute_hypotheses


class MetroAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.latest_names, cls.quality = load_data(DEFAULT_DATA)
        cls.daily = make_daily_table(cls.raw, cls.latest_names)
        cls.periods, cls.weekday, cls.groups = summarize_stations(cls.daily)
        cls.results, cls.paired, _, _ = compute_hypotheses(
            cls.daily, cls.periods, cls.weekday, cls.groups
        )

    def test_row_and_station_counts(self):
        self.assertEqual(self.quality["valid_rows"], 199290)
        self.assertEqual(self.quality["empty_rows_removed"], 134)
        self.assertEqual(self.quality["line_station_ids"], 273)
        self.assertEqual(self.quality["days"], 365)
        self.assertEqual(len(self.daily), 99645)

    def test_same_station_names_are_combined(self):
        # 2025년 4월에 이름이 바뀐 역도 같은 번호 기준으로 유지되는지 확인
        self.assertEqual(self.quality["station_ids_with_name_change"], 3)
        self.assertEqual(self.daily.groupby(["호선", "역번호"]).ngroups, 273)

    def test_ratios_are_valid(self):
        self.assertTrue(self.daily["출근집중도"].between(0, 1).all())
        self.assertTrue(self.daily["퇴근집중도"].between(0, 1).all())
        self.assertTrue(self.daily["출근방향성"].between(-1, 1).all())

    def test_each_station_has_both_periods(self):
        self.assertEqual(len(self.weekday), 273)
        self.assertEqual(len(self.periods), 546)
        self.assertEqual(len(self.paired), 273)
        self.assertEqual(set(self.periods["평일주말"].unique()), {"평일", "주말"})

    def test_five_volume_groups(self):
        self.assertEqual(len(self.groups), 5)
        self.assertEqual(int(self.groups["역수"].sum()), 273)
        self.assertTrue((self.groups["집중도90-10차이_pp"] >= 0).all())

    def test_hypothesis_results_reproducible(self):
        self.assertEqual(self.results["h2"]["weekday_boarding_dominant_stations"] +
                         self.results["h2"]["weekday_alighting_dominant_stations"], 273)
        self.assertGreater(self.results["h1"]["example_morning_ratio_difference_percentage_points"], 0)
        self.assertEqual(self.results["h3"]["station_count"], 273)


if __name__ == "__main__":
    unittest.main()

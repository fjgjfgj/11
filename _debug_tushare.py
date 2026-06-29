"""测试 Tushare API 可用接口"""
import os
import tushare as ts

os.environ["TUSHARE_TOKEN"] = "d9cd377ab26ae2b95909a7d7e576c076eda1f5e749c485ce6cffadd6"
ts.set_token("d9cd377ab26ae2b95909a7d7e576c076eda1f5e749c485ce6cffadd6")
pro = ts.pro_api()

# 测试不同的 API
tests = [
    ("fund_daily", {"ts_code": "510300.SH", "start_date": "20250101", "end_date": "20250626"}),
    ("daily", {"ts_code": "510300.SH", "start_date": "20250101", "end_date": "20250626"}),
    ("fund_portfolio", {"ts_code": "510300.SH"}),
]
for name, params in tests:
    try:
        fn = getattr(pro, name)
        df = fn(**params)
        if df is not None and not df.empty:
            print(f"✅ {name}: {len(df)} rows, cols={list(df.columns)}")
            print(df.head(2))
        else:
            print(f"❌ {name}: empty")
    except Exception as e:
        print(f"❌ {name}: {e}")

# 也试试 ts.pro_bar
try:
    df = ts.pro_bar(ts_code="510300.SH", asset="FD", start_date="20250101", end_date="20250626")
    if df is not None and not df.empty:
        print(f"✅ pro_bar: {len(df)} rows")
        print(df.head(2))
    else:
        print(f"❌ pro_bar: empty")
except Exception as e:
    print(f"❌ pro_bar: {e}")

# 看看是什么级别的账户
try:
    df = pro.api_info()
    print("API info:", df)
except Exception as e:
    print(f"API info: {e}")

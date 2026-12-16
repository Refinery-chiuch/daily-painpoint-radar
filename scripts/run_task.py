from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

now_kst = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")
result_md = f"# 정기 실행 결과\n\n- 실행 시각: {now_kst}\n- 상태: 정상 완료\n"

out_dir = Path("output")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "latest_result.md").write_text(result_md, encoding="utf-8")

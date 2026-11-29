name: Stock Scanner & Auto Demo Portfolio

on:
  schedule:
    - cron: "*/30 13-21 * * 1-5"   # שעות מסחר בארה"ב (UTC), ימי שני-שישי
  workflow_dispatch:
    inputs:
      tickers:
        description: "מניות לבדיקה ידנית (מופרד בפסיקים)"
        required: false
        default: ""
      profit_target_pct:
        description: "יעד רווח באחוזים"
        required: false
        default: "6"

permissions:
  contents: write

concurrency:
  group: scanner
  cancel-in-progress: false

jobs:
  run-scanner:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install yfinance pandas numpy requests
      - name: Run scanner
        env:
          INPUT_TICKERS: ${{ github.event.inputs.tickers }}
          INPUT_PROFIT_TARGET_PCT: ${{ github.event.inputs.profit_target_pct }}
          WATCHLIST_TICKERS: ${{ secrets.WATCHLIST_TICKERS }}
          EXTRA_TICKERS: ${{ secrets.EXTRA_TICKERS }}
          MACRO_RATES_TREND: ${{ secrets.MACRO_RATES_TREND }}
          MACRO_GEO_FX: ${{ secrets.MACRO_GEO_FX }}
          SEC_USER_AGENT: ${{ secrets.SEC_USER_AGENT }}
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
          TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}
        run: python run_scanner.py
      - name: Commit and push JSON files
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          for f in latest_scan.json demo_portfolio.json manual_state.json manual_scan.json; do
            if [ -f "$f" ]; then git add "$f"; fi
          done
          if git diff --staged --quiet; then echo "no changes"; exit 0; fi
          git commit -m "chore: update scan and portfolios"
          for i in 1 2 3 4 5; do
            git pull --rebase -X theirs origin "$GITHUB_REF_NAME" && git push && exit 0
            echo "push failed, retry $i"; sleep $((i*5))
          done
          exit 1

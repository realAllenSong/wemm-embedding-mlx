# Hero GIF: real wemm-mlx output on the staged demo folder (promo/make_demo.py).
#   WEMM_MODEL=/path/to/WeMM-Embedding-Omni-0.9B-MLX vhs promo/hero.tape     (run from the repo root)
Output assets/hero.gif
Set Shell "bash"
Set FontSize 17
Set Width 1180
Set Height 340
Set Padding 22
Set Theme "Catppuccin Latte"
Set TypingSpeed 35ms
Set WaitPattern /^\$\s*$/
Set WaitTimeout 60s

Hide
Type "export PATH=$PWD/.venv/bin:$PATH WEMM_MLX_HOME=$(mktemp -d) PS1='$ ' && clear" Enter
Sleep 500ms
Show

Type 'wemm-mlx find "the pricing page with three plans" --in assets/demo --top 3' Enter
Wait
Sleep 1.5s
Type 'wemm-mlx find "where the revenue-by-region chart appears" --in assets/demo --kind video --top 2 -q' Enter
Wait
Sleep 1.5s
Type 'wemm-mlx find "收据上的总金额" --in assets/demo --top 2 -q' Enter
Wait
Sleep 3s

![zaslon-bench](cover.jpg)

# ZASLON Bench

Скилл и локальный измеритель для Ollama. Можно передать SKILL.md своему агенту или запустить скрипт самостоятельно. Требуются Python 3.10+, запущенная Ollama и уже установленная локальная модель. Для подключения в Codex помести каталог со SKILL.md и bench.py в ~/.codex/skills/zaslon-bench.

Проверь `ollama list` и подставь точный тег в команду.

```sh
python3 bench.py qwen2.5-coder:7b --option num_batch --a 128 --b 256 --out first.json
python3 bench.py qwen2.5-coder:7b --option num_batch --a 256 --b 128 --out reverse.json
python3 compare.py first.json reverse.json
```

compare.py проверяет совпадение модели, digest, версии сервера, параметров и порядка прогонов. Для обоих экспериментов отношение считается в направлении первого запуска. Для decode_tps больше единицы означает ускорение, для ttft_ms и wall_ms желательно меньше единицы. same_direction показывает совпадение направления в двух запусках. Статистическую значимость он не оценивает.

Два прогрева и восемь замеров на команду занимают вычислительные ресурсы. Проверь локальность модели и конфигурацию сервера. Скрипт обращается к 127.0.0.1:11434. Не скачивает модели. Для проверки логики без сервера есть `python3 -m unittest`.

В отчёте смотри rows, medians, decode_ratio и ttft_ratio. Пример интерпретации синтетических чисел — 20 и 24 токена/с дают 1,2. Задержка 400 и 480 мс при том же отношении означает ухудшение. В обратном запуске роли параметров поменяны. Не объединяй результаты при смене digest. Код возврата 1 означает, что измерение нельзя принять. Подробные границы теста в SKILL.md. Ускорение зависит от задачи и оборудования.

Методика основана на [inference-optimisation](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc1996aa23c67139c755fe541c9d4be0) от Sybil Solutions. Русский протокол и исполняемый тест Ollama разработаны ZASLON. Лицензия MIT, см. LICENSE и LICENSE.upstream. [Документация счётчиков](https://docs.ollama.com/api/generate).

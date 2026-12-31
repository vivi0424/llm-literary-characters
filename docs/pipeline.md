# Запросы к моделям

Нужно, только если вы хотите заново получить ответы моделей или обработать другие тексты.

1. Скопируйте `.env.example` в `.env` и впишите ключи. Файл `.env` не публикуйте: он уже перечислен в `.gitignore`.
2. Положите рассказы (`.txt`) в папку `texts/`. Имена файлов выборки – в `data/stories70.txt`.
3. Для промпта с примерами (`P1fs`) положите тексты двух рассказов в `texts/examples/`: `morozov_perpetuum_mobile_1914.txt` (М. Морозов, «Perpetuum mobile») и `kozyrev_imeniny_1925.txt` (М. Козырев, «Именины»). По умолчанию запускаются P0, P1 и P2; для `P1fs` добавьте к команде `run` параметр `--prompts P1fs`.
4. Запустите из корня репозитория:

```
python src/characters_pipeline.py scan --texts texts
python src/characters_pipeline.py run --files data/stories70.txt --dry-run
python src/characters_pipeline.py run --files data/stories70.txt

python src/yandex_ai_studio.py scan --texts texts
python src/yandex_ai_studio.py run --files data/stories70.txt

python src/yandex_ai_studio.py export
python src/yandex_ai_studio.py status
```

`characters_pipeline.py` работает с Groq и GigaChat, `yandex_ai_studio.py` – с YandexGPT и DeepSeek. Кэш и экспорт у них общие; результат – `work/results/characters.xlsx`.

- **Повторный запуск безопасен.** Готовые ответы берутся из папки `work/`, запрос второй раз не отправляется.
- **Рассказы не обрезаются.** Если рассказ не помещается в лимит модели, он пропускается со статусом «не помещается».
- **Промпты версионируются.** Изменение текста промпта или параметров создаёт новую папку в кэше, старые ответы сохраняются.
- **Траты.** `yandex_ai_studio.py` останавливается при достижении `YC_MAX_RUB`. Стоимость считается по ценам, записанным в скрипте на декабрь 2026 г.; сверяйте её со счётом.

Статусы: `ok`, `частично` (ответ обрезан по лимиту), `не помещается`, `отказ (фильтр)`, `ошибка разбора`.

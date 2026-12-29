# Рабочий цикл и смысл проверок

Исполнять команды из корня MetallurgyDB 1.3. Заменить переменные в угловых скобках фактическими ключами/хешами из вывода предыдущей команды. Для другой базы вызвать те же подкоманды непосредственно у скриптов из папки навыка, передав `--root` перед подкомандой.

| Программа | Подкоманды |
| --- | --- |
| [acquire.py](../scripts/acquire.py) | `search`, `hits`, `references`, `fetch` |
| [source_store.py](../scripts/source_store.py) | `add`, `activate`, `need`, `attempt`, `attach`, `reject`, `queue`, `audit` |
| [citation_trail.py](../scripts/citation_trail.py) | `relate`, `relations` |

Пример локального реестра без доступа к сети из корня MySkills. Команды создают учебную базу в отдельном каталоге.

```sh
python skills/calphad-source-researcher/scripts/source_store.py --root study add --title "Synthetic experiment" --citekey experiment
python skills/calphad-source-researcher/scripts/source_store.py --root study queue
```

В MetallurgyDB с настроенным доступом к источникам применяют следующий порядок.

```text
python tools/research.py search "Ni Al liquid enthalpy of mixing drop calorimetry" --limit 40 --page-size 20
python tools/research.py hits <run_id>
python tools/research.py activate <citekey> --priority high
python tools/research.py fetch --run <run_id>
python tools/research.py references <citekey> --limit 25
python tools/research.py queue --csv manual_download.csv
python tools/research.py attach <citekey> incoming/paper.pdf --role article --verified --origin "user upload" --note "Сверены DOI, титульный лист и таблица 2 на с. 6"
python tools/research.py audit
python tools/research.py queue --csv manual_download.csv
```

Команда `references` читает библиографию, депонированную в Crossref. При обрыве или неполноте взять библиографию из полного текста; для независимого поиска цитирующих работ использовать доступный указатель. Внешние службы могут вернуть аннотацию, ошибку доступа, пустую библиографию или частичную выдачу. Сохранить точное наблюдение. Если по запросу ничего не возвращено, проверить синонимы свойства, советское/оригинальное название журнала, пары транслитераций и авторов; воспользоваться указателем из обзора.

Для авторского отчёта без DOI зарегистрировать `add --title ... --authors ... --year ... --url ...`. Если исследователи первично опубликовали цифровой набор от собственного имени с самостоятельной библиографической идентичностью, использовать `add --kind dataset` и `attach --role primary_data`. Для карточки ThermoML, составленной из чужой статьи, привязать JSON к статье как `data` и отдельно запросить её полный текст. Для чужих точек, приведённых в оценке, зарегистрировать оба источника и направление `reprints_data_from`. Открытие статьи подтверждает документ. Проверить происхождение каждого конкретного эксперимента по разделу методики и сноскам таблицы.

Для прежних строк MetallurgyDB сохранить хеш из payload как атрибут использованных байтов. Если в архиве появился PDF, а прежний локатор указывает в JSON, проверить/восстановить конкретный JSON либо повторить извлечение и сохранить новую ревизию. Не приписывать старый хеш PDF. В отчёте различать «полный текст есть», «именно этот снимок данных сохранён», «место проверено» и «эксперт принял значение».

## Материалы для изучения

- [Research Papers Skill](https://github.com/marciob/skill-research-papers) документирует многоступенчатый поиск открытых копий, извлечение текста и кэш источников.
- [CoLRev](https://github.com/CoLRev-Environment/colrev) и его [пример автоматической и ручной стадий получения PDF](https://fs-ise.github.io/C5-DM-vignette/) показывают управление остатком работ после автоматического поиска.
- [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) описывает публикационные метаданные; [Unpaywall API](https://unpaywall.org/products/api) возвращает зарегистрированные открытые версии по DOI при передаче контактного email.

Для исполнения прилагаемых скриптов достаточно стандартной библиотеки Python. Внешние проекты выше можно изучить отдельно.

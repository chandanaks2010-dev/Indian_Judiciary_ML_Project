# Disposal dataset audit (NI s.138, Karnataka)

- Source: DDL labeled Parquet `karnataka_labeled.parquet` filtered to category 'NI s.138'; keys: `disp_name_key.csv`, `purpose_name_key.csv`.
- Total records: 237,027; total columns in Parquet: 26 (plus 2 decoded label columns)
- Fully duplicated records: 0; duplicated ddl_case_id: 0
- Required columns present: disp_name=True, purpose_name=True, date_of_filing=True, date_of_decision=True
- Unique raw `disp_name` codes: 42; unique decoded labels: 33 (codes are year-specific; decode with year + code)
- Unique raw `purpose_name` codes: 1400; decoded labels: 526; missing purpose_name: 1,735
- Rows labelled `disposition var missing`: 64,289 (99.8% have no decision date)
- Eligible (3-year follow-up, valid dates) rows: 123,709
- Labels with < 500 eligible rows (insufficient): abated, disposed, compounded, plea bargaining, probation, decided, converted, ex-parte, plead guilty, judgement, bail refused, partly decreed, died, quash, fine, remanded, 258 crpc

## Column types and missing values

|                   | dtype          |   missing |   missing_pct |
|:------------------|:---------------|----------:|--------------:|
| ddl_case_id       | str            |         0 |          0    |
| year              | str            |         0 |          0    |
| dist_code         | str            |         0 |          0    |
| court_no          | str            |         0 |          0    |
| cino              | str            |         0 |          0    |
| judge_position    | str            |         0 |          0    |
| type_name         | str            |         0 |          0    |
| purpose_name      | str            |      1735 |          0.73 |
| disp_name         | str            |         0 |          0    |
| date_of_filing    | datetime64[us] |         0 |          0    |
| date_of_decision  | datetime64[us] |     64172 |         27.07 |
| date_first_list   | datetime64[us] |      5068 |          2.14 |
| date_last_list    | datetime64[us] |      8811 |          3.72 |
| date_next_list    | datetime64[us] |       766 |          0.32 |
| act               | str            |         5 |          0    |
| section           | str            |         0 |          0    |
| criminal          | str            |         0 |          0    |
| act_s             | str            |         0 |          0    |
| section_s         | str            |         0 |          0    |
| type_name_s       | str            |         0 |          0    |
| district_name     | str            |         0 |          0    |
| category          | str            |         0 |          0    |
| delay_days        | float64        |     64716 |         27.3  |
| band              | str            |         0 |          0    |
| eligible          | bool           |         0 |          0    |
| bad_decision_date | bool           |         0 |          0    |
| disp_name_s       | str            |         0 |          0    |
| purpose_name_s    | str            |      2362 |          1    |

## Decoded disp_name labels (frequency and eligible-row frequency)

| disp_name_s             |   all_rows |   eligible_rows | insufficient   |
|:------------------------|-----------:|----------------:|:---------------|
| disposition var missing |      64289 |           16753 | False          |
| closed                  |      37893 |           29746 | False          |
| procedural              |      27548 |            3314 | False          |
| dismissed               |      19456 |           14460 | False          |
| transferred             |      19189 |           13332 | False          |
| referred to lok adalat  |      15116 |            7543 | False          |
| other                   |      14517 |           10230 | False          |
| compromise              |       7716 |            7545 | False          |
| allowed                 |       5406 |            4264 | False          |
| disposed-otherwise      |       4939 |            1587 | False          |
| convicted               |       4157 |            2567 | False          |
| withdrawn               |       4047 |            3345 | False          |
| reject                  |       3844 |            3151 | False          |
| acquitted               |       3609 |            2424 | False          |
| settled                 |       1939 |            1012 | False          |
| committed               |       1610 |            1325 | False          |
| abated                  |        438 |             284 | True           |
| disposed                |        433 |             419 | True           |
| compounded              |        349 |             119 | True           |
| plea bargaining         |        134 |              54 | True           |
| probation               |        119 |              25 | True           |
| decided                 |         72 |              27 | True           |
| converted               |         68 |              67 | True           |
| ex-parte                |         44 |              41 | True           |
| plead guilty            |         43 |              39 | True           |
| judgement               |         19 |              18 | True           |
| bail refused            |         14 |               2 | True           |
| partly decreed          |          9 |               8 | True           |
| died                    |          6 |               4 | True           |
| quash                   |          1 |               1 | True           |
| fine                    |          1 |               1 | True           |
| remanded                |          1 |               1 | True           |
| 258 crpc                |          1 |               1 | True           |

## Top 40 decoded purpose_name labels

| purpose_name_s             |   rows |
|:---------------------------|-------:|
| summons                    |  43569 |
| sworn statement            |  34727 |
| evidence                   |  19582 |
| appearance of accussed     |  18932 |
| order                      |  14127 |
| appearance                 |  10863 |
| nbw                        |  10405 |
| issue                      |   7619 |
| hearing                    |   7610 |
| call on                    |   7583 |
| judgement                  |   6618 |
| first hearing              |   5428 |
| notice                     |   5294 |
| a.d.r.                     |   4782 |
| nbw to accused             |   4768 |
| steps                      |   4230 |
| framing of charge or  plea |   3503 |
| cognizance                 |   2831 |
| nan                        |   2362 |
| appearance of party        |   1807 |
| argument                   |   1806 |
| ss to accused              |   1680 |
| settlement                 |   1302 |
| referred to lokadalat      |   1173 |
| s st                       |   1138 |
| plea                       |    928 |
| warrant to accused         |    881 |
| warrant                    |    696 |
| for steps                  |    461 |
| for sworn statement        |    387 |
| statement                  |    378 |
| plea/charge                |    375 |
| balance payment            |    373 |
| hearing.                   |    277 |
| calling                    |    263 |
| a.d.r.-criminal            |    247 |
| hearing  criminal          |    243 |
| cross of pw1               |    242 |
| balance                    |    240 |
| others                     |    239 |

Full tables: `audit_*.csv` in this folder.
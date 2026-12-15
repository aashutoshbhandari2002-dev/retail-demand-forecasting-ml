# Backend and API milestone

Processing a million-row workbook takes minutes. A web request should take milliseconds.

In my forecasting project, the API answers an upload straight away with "202 Accepted", then does the work
in the background while the dashboard checks on progress.

Coming from Laravel, much of FastAPI felt familiar: routes, validation, services, migrations. Type hints
doing the validation and the documentation was new, and I like it.

My favourite bug: every test passed, but the dashboard's table columns were in the wrong order. The tests
used SQLite, which keeps the order of JSON keys. PostgreSQL's JSONB does not.

Passing tests show that the code works where you tested it. Now I also run the suite on PostgreSQL.

#FastAPI #PostgreSQL #BackendDevelopment

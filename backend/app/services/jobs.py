"""Long-running work happens in a background thread, one job at a time."""

import threading

# Parsing a million-row workbook and training models each need a lot of memory, so jobs
# queue behind this lock instead of running together.
heavy_job = threading.Lock()

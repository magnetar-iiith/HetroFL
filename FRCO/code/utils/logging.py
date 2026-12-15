import pandas as pd
import os

class Logger:
    def __init__(self, filepath):
        self.filepath = filepath
        self.records = []

    def log(self, record):
        self.records.append(record)
        
    def save(self):
        df = pd.DataFrame(self.records)
        df.to_csv(self.filepath, index=False)

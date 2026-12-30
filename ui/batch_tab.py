"""Beş yöntemli karşılaştırma; ayrı süreç."""
import csv,json,sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from PySide6.QtCore import QProcess,QProcessEnvironment
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QSpinBox,QPushButton,QLabel,QProgressBar,QPlainTextEdit,QTableWidget,QTableWidgetItem,QHeaderView,QMessageBox,QCheckBox,QFileDialog)
ROOT=Path(__file__).resolve().parent.parent

class BatchTab(QWidget):
    def __init__(self,on_results,get_scenario):
        super().__init__(); self.on_results=on_results; self.get_scenario=get_scenario; self.output=None; self.buffer=b''; layout=QVBoxLayout(self)
        text=QLabel('DE / NSGA-II / CMA-ES / Bayesçi / L2O + CMA-ES. Ortak online FEs; L2O çevrimdışı eğitim maliyeti ayrı kaydedilir.'); text.setWordWrap(True); layout.addWidget(text)
        form=QFormLayout(); self.runs=QSpinBox(); self.runs.setRange(1,100); self.runs.setValue(30); self.budget=QSpinBox(); self.budget.setRange(20,30000); self.budget.setSingleStep(10); self.budget.setValue(120); self.seed=QSpinBox(); self.seed.setRange(0,1000000); self.seed.setValue(42)
        self.custom=QCheckBox('Simülasyon sekmesindeki modeli kullan'); form.addRow('Koşu sayısı',self.runs); form.addRow('FEs / yöntem / koşu',self.budget); form.addRow('İlk seed',self.seed); form.addRow(self.custom); layout.addLayout(form)
        controls=QHBoxLayout(); self.start=QPushButton('Karşılaştırmayı başlat'); self.start.setObjectName('primary'); self.stop=QPushButton('Durdur'); self.stop.setEnabled(False); self.open=QPushButton('Sonuç klasörü aç'); self.start.clicked.connect(self.run); self.stop.clicked.connect(self.cancel); self.open.clicked.connect(self.choose); controls.addWidget(self.start); controls.addWidget(self.stop); controls.addWidget(self.open); layout.addLayout(controls)
        self.bar=QProgressBar(); self.bar.setRange(0,1000); layout.addWidget(self.bar); self.status=QLabel('Hazır'); layout.addWidget(self.status)
        self.table=QTableWidget(0,6); self.table.setHorizontalHeaderLabels(['Senaryo','Yöntem','Ortalama J','Std. J','MAE','TV']); self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch); layout.addWidget(self.table,1)
        self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(1000); layout.addWidget(self.log,1)
        self.process=QProcess(self); self.process.setWorkingDirectory(str(ROOT)); self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels); env=QProcessEnvironment.systemEnvironment(); env.insert('PYTHONIOENCODING','utf-8'); self.process.setProcessEnvironment(env); self.process.readyReadStandardOutput.connect(self.read); self.process.finished.connect(self.finished); self.process.errorOccurred.connect(self.error)
    def run(self):
        if self.budget.value()%10: QMessageBox.warning(self,'Ayar','FEs 10 katı olmalı.'); return
        self.output=ROOT/'results_batch'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); args=['-X','utf8','-u',str(ROOT/'benchmark.py'),'--out',str(self.output),'--runs',str(self.runs.value()),'--budget',str(self.budget.value()),'--seed',str(self.seed.value())]
        if self.custom.isChecked():
            try:
                scenario=self.get_scenario(); path=self.output.parent/(self.output.name+'_scenario.json'); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(asdict(scenario)),encoding='utf-8'); args+=['--scenario-json',str(path)]
            except Exception as exc: QMessageBox.warning(self,'Model',str(exc)); return
        self.buffer=b''; self.log.clear(); self.table.setRowCount(0); self.bar.setValue(0); self.status.setText('Eğitim verisi hazırlanıyor…'); self.start.setEnabled(False); self.stop.setEnabled(True); self.process.start(str(Path(sys.executable).with_name('python.exe')) if sys.platform=='win32' and Path(sys.executable).name.lower()=='pythonw.exe' else sys.executable,args)
    def read(self):
        self.buffer+=bytes(self.process.readAllStandardOutput())
        while b'\n' in self.buffer:
            line,self.buffer=self.buffer.split(b'\n',1); line=line.decode('utf-8',errors='replace').strip()
            if line.startswith('@BATCH '):
                try:
                    e=json.loads(line[7:]); self.bar.setValue(int(1000*e['done']/e['total'])); self.status.setText(f"Koşu {e['run']} • {e['method']} • J={e['best']:.5f}")
                except (ValueError,KeyError): self.log.appendPlainText(line)
            else: self.log.appendPlainText(line)
    def cancel(self): self.process.kill()
    def error(self,*_): self.log.appendPlainText(self.process.errorString()); self.start.setEnabled(True); self.stop.setEnabled(False)
    def finished(self,code,status):
        self.read(); self.start.setEnabled(True); self.stop.setEnabled(False)
        if code==0 and (self.output/'summary.csv').exists(): self.bar.setValue(1000); self.status.setText('Tamamlandı'); self.load(self.output)
        else: self.status.setText('Durduruldu veya hata oluştu; kısmi sonuçlar saklandı.')
    def choose(self):
        folder=QFileDialog.getExistingDirectory(self,'Karşılaştırma sonuçları',str(ROOT/'results_batch'))
        if folder: self.load(Path(folder))
    def load(self,folder):
        try:
            with (folder/'summary.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
            self.table.setRowCount(len(rows))
            for i,r in enumerate(rows):
                for j,k in enumerate(['scenario','method','J_mean','J_sd','MAE_mean','TV_Hz_mean']): self.table.setItem(i,j,QTableWidgetItem(r[k] if j<2 or not r[k] else f'{float(r[k]):.6g}'))
            self.log.appendPlainText(str(folder)); self.on_results(folder)
        except Exception as exc: QMessageBox.warning(self,'Sonuç okunamadı',str(exc))

"""GUI V1: simülasyon, referans deney süreci ve çıktı inceleme."""
import csv
import json
import sys
from dataclasses import replace, asdict
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QWidget, QMainWindow, QTabWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QGroupBox, QLabel, QDoubleSpinBox, QSpinBox, QComboBox, QPushButton,
    QMessageBox, QPlainTextEdit, QProgressBar, QTableWidget, QTableWidgetItem,
    QHeaderView, QScrollArea, QFileDialog, QSplitter, QAbstractItemView, QSizePolicy,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from ui.batch_tab import BatchTab
from model import Plant, Scenario, BASELINE, TRAIN, VALIDATION, simulate, metrics, weighted_score

ROOT = Path(__file__).resolve().parent.parent


def note(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet('color: #40566c;')
    return label


def spin(value, low, high, step, decimals=2):
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    box.setKeyboardTracking(False)
    return box


class SimulationTab(QWidget):
    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.addWidget(note('Simülasyon modeli • Saha verisiyle doğrulanmış bir dijital ikiz değildir. PID çıkışı gerçek bir cihaza gönderilmez.'))
        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)
        left = QWidget(); form_layout = QVBoxLayout(left)
        form_layout.setContentsMargins(0, 0, 8, 0)
        controls = QGroupBox('Senaryo ve PID ayarları'); form = QFormLayout(controls)
        self.scenario = QComboBox(); self.scenario.addItems(['Nominal eğitim', 'Ayrı doğrulama'])
        form.addRow('Senaryo', self.scenario)
        self.kp = spin(BASELINE[0], 0, 10, .005, 10)
        self.ki = spin(BASELINE[1], 0, 1, .0001, 10)
        self.kd = spin(BASELINE[2], 0, 100, .1, 10)
        for label, field in [('Kp', self.kp), ('Ki', self.ki), ('Kd', self.kd)]: form.addRow(label, field)
        form_layout.addWidget(controls)
        pump = QGroupBox('Pompa modeli'); pform = QFormLayout(pump)
        self.target1 = spin(90, 0, 300, 5)
        self.target2 = spin(90, 0, 300, 5)
        self.qmax = spin(112, 1, 500, 5)
        self.tau = spin(45, 2, 600, 5)
        self.delay = spin(.5, 0, 1800, .5, 1)
        self.fmin = spin(30, 0, 100, 1)
        self.fmax = spin(50, 1, 100, 1)
        self.threshold = spin(35, 0, 100, 1)
        for label, field in [('Hedef 1 (m³/h)',self.target1),('Hedef 2 (m³/h)',self.target2),('Maks. debi (m³/h)',self.qmax),('Zaman sabiti (s)',self.tau),('Ölçüm gecikmesi (s)',self.delay),('Min. frekans (Hz)',self.fmin),('Maks. frekans (Hz)',self.fmax),('Debi eşiği (Hz)',self.threshold)]: pform.addRow(label, field)
        form_layout.addWidget(pump)
        form_layout.addWidget(note('Δt = 0,5 s, süre = 3600 s. Hedef 2, 1800. saniyede devreye girer. Gecikme, modelin Δt değerinin katı olmalı. Başlangıç frekansı ve PID bias, seçilen eşik değeridir.'))
        run = QPushButton('Simülasyonu çalıştır'); run.setObjectName('primary'); run.clicked.connect(self.run)
        reset = QPushButton('Varsayılan PID ve senaryoya dön'); reset.clicked.connect(self.reset)
        form_layout.addWidget(run); form_layout.addWidget(reset); form_layout.addStretch()
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(left); scroll.setMinimumWidth(315)
        split.addWidget(scroll)
        right = QWidget(); rlayout = QVBoxLayout(right)
        self.figure = Figure(figsize=(8, 6), layout='constrained'); self.canvas = FigureCanvasQTAgg(self.figure)
        self.flow, self.freq = self.figure.subplots(2, 1, sharex=True)
        rlayout.addWidget(NavigationToolbar2QT(self.canvas, right)); rlayout.addWidget(self.canvas, 1)
        self.summary = QLabel(); self.summary.setWordWrap(True); self.summary.setObjectName('summary'); rlayout.addWidget(self.summary)
        split.addWidget(right); split.setStretchFactor(1, 1); split.setSizes([340, 850])
        self.loaded_scenario = TRAIN
        self.scenario.currentIndexChanged.connect(self.load_scenario)
        self.run()

    def load_scenario(self):
        s = TRAIN if self.scenario.currentIndex() == 0 else VALIDATION
        self.loaded_scenario = s
        for field, value in [(self.target1,s.target1),(self.target2,s.target2),(self.qmax,s.plant.qmax),(self.tau,s.plant.tau),(self.delay,s.plant.delay),(self.fmin,s.plant.fmin),(self.fmax,s.plant.fmax),(self.threshold,s.plant.threshold)]: field.setValue(value)

    def reset(self):
        self.scenario.setCurrentIndex(0); self.load_scenario()
        for box, value in zip((self.kp,self.ki,self.kd),BASELINE): box.setValue(value)
        self.run()

    def current_scenario(self):
        s = self.loaded_scenario
        p = replace(s.plant, qmax=self.qmax.value(), tau=self.tau.value(), delay=self.delay.value(), fmin=self.fmin.value(), fmax=self.fmax.value(), threshold=self.threshold.value(), initial_hz=self.threshold.value(), bias=self.threshold.value())
        s = replace(s, plant=p, target1=self.target1.value(), target2=self.target2.value())
        return s


    def apply_result(self, gains, scenario):
        self.scenario.setCurrentIndex(0 if scenario.name == TRAIN.name else 1)
        self.loaded_scenario = scenario
        for field, value in [(self.target1,scenario.target1),(self.target2,scenario.target2),(self.qmax,scenario.plant.qmax),(self.tau,scenario.plant.tau),(self.delay,scenario.plant.delay),(self.fmin,scenario.plant.fmin),(self.fmax,scenario.plant.fmax),(self.threshold,scenario.plant.threshold)]: field.setValue(value)
        for box,value in zip((self.kp,self.ki,self.kd),gains): box.setValue(value)
        self.run()

    def run(self):
        try:
            s = self.current_scenario()
            data = simulate([self.kp.value(),self.ki.value(),self.kd.value()], s)
            base = simulate(BASELINE,s); m = metrics(data)
        except Exception as exc:
            QMessageBox.warning(self,'Simülasyon hatası',str(exc)); return
        t,r,q,y,f = data.T; bt,_,bq,_,bf = base.T
        self.flow.clear(); self.freq.clear()
        self.flow.plot(t/60,r,'--',color='#64748b',label='Hedef')
        self.flow.plot(bt/60,bq,color='#9ba9ba',label='Başlangıç PID')
        self.flow.plot(t/60,q,color='#087f8c',label='Seçili PID – gerçek model debisi')
        self.flow.plot(t/60,y,':',color='#cc8126',label='Gecikmeli ölçüm')
        self.freq.plot(bt/60,bf,color='#9ba9ba',label='Başlangıç PID')
        self.freq.plot(t/60,f,color='#087f8c',label='Seçili PID')
        self.flow.set_ylabel('Debi (m³/h)'); self.freq.set_ylabel('Frekans (Hz)'); self.freq.set_xlabel('Zaman (dk)')
        for axis in (self.flow,self.freq): axis.grid(alpha=.2); axis.legend(fontsize=8,loc='best')
        self.canvas.draw_idle()
        settle = f"{m['settling_s']:.0f} s" if m['settling_s'] is not None else ('uygulanmaz (hedef değişiyor)' if s.target1!=s.target2 else 'yerleşmedi')
        self.summary.setText(f"MAE: {m['MAE']:.3f} m³/h    |    TV: {m['TV_Hz']:.3f} Hz    |    J: {weighted_score([m['f1'],m['f2']]):.5f}\nAşım: {m['max_above_target']:.3f} m³/h    |    Yerleşme: {settle}")


class ResultsTab(QWidget):
    def __init__(self,on_apply):
        super().__init__(); self.on_apply=on_apply; self.rows=[]; self.settings=None; layout=QVBoxLayout(self)
        row=QHBoxLayout(); self.path_label=QLabel('Klasör seçilmedi'); self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        choose=QPushButton('Sonuç klasörü seç'); choose.clicked.connect(self.choose)
        row.addWidget(self.path_label,1); row.addWidget(choose); layout.addLayout(row)
        self.table=QTableWidget(0,8); self.table.setHorizontalHeaderLabels(['Senaryo','Yöntem','Kp','Ki','Kd','MAE','TV (Hz)','J']); self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents); self.table.horizontalHeader().setStretchLastSection(False); self.table.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeMode.Stretch); self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows); self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setMaximumHeight(230); layout.addWidget(self.table)
        controls=QHBoxLayout(); self.kind=QComboBox(); self.kind.addItems(['Yöntem karşılaştırması','Pareto adayları']); self.kind.currentIndexChanged.connect(self.fill_table)
        apply=QPushButton('Seçili PID ve model ile simülasyonu aç'); apply.clicked.connect(self.apply_selected)
        controls.addWidget(self.kind); controls.addWidget(apply,1); layout.addLayout(controls)
        layout.addWidget(note('Grafikler dosyadan gösterilir. Rastgele örnekleme çıktıları, NSGA-II olarak yorumlanmamalıdır.'))
        self.graphs=QComboBox(); self.graphs.currentIndexChanged.connect(self.show_graph); layout.addWidget(self.graphs)
        self.image=QLabel('Grafik yok'); self.image.setAlignment(Qt.AlignmentFlag.AlignCenter); self.image.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored); self.image.setMinimumSize(100,100)
        layout.addWidget(self.image,1); self.folder=None; self.pix=QPixmap()
        if (ROOT/'results_local'/'metrics.csv').exists(): self.load(ROOT/'results_local')
        elif (ROOT/'results'/'metrics.csv').exists(): self.load(ROOT/'results')
        elif (ROOT/'results_example'/'metrics.csv').exists(): self.load(ROOT/'results_example')

    def choose(self):
        folder=QFileDialog.getExistingDirectory(self,'Sonuç klasörü seç',str(ROOT))
        if folder: self.load(Path(folder))

    def load(self,folder):
        try:
            with (folder/'metrics.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
            with (folder/'pareto.csv').open(encoding='utf-8-sig',newline='') as f: pareto=list(csv.DictReader(f))
            settings=json.loads((folder/'settings.json').read_text(encoding='utf-8'))
        except Exception as exc:
            QMessageBox.warning(self,'Sonuç okunamadı',str(exc)); return
        self.folder=folder; self.path_label.setText(str(folder)); self.metric_rows=rows; self.pareto_rows=pareto; self.settings=settings
        self.fill_table()
        self.graphs.blockSignals(True); self.graphs.clear()
        for title,name in [('Eğitim senaryosu','nominal_egitim.png'),('Ayrı doğrulama','ayri_dogrulama.png'),('Pareto cephesi','pareto.png'),('DE yakınsama','convergence.png'),('Ortalama yakınsama','mean_convergence.png'),('Eğitim kutu grafiği','nominal_egitim_boxplot.png'),('Doğrulama kutu grafiği','ayri_dogrulama_boxplot.png')]:
            if (folder/name).exists(): self.graphs.addItem(title,name)
        self.graphs.blockSignals(False); self.show_graph()

    def fill_table(self):
        if not hasattr(self,'metric_rows'): return
        if self.kind.currentIndex()==0:
            self.rows=self.metric_rows
        else:
            self.rows=[dict(r,scenario=TRAIN.name,method=self.settings['multi_method']+(' (seçili)' if r['selected']=='1' else ''),MAE=float(r['f1'])*90,TV_Hz=float(r['f2'])*100) for r in self.pareto_rows]
        fields=['scenario','method','Kp','Ki','Kd','MAE','TV_Hz','J']
        self.table.setRowCount(len(self.rows))
        for i,r in enumerate(self.rows):
            for j,k in enumerate(fields):
                v=r[k] if j<2 else f'{float(r[k]):.8g}'
                self.table.setItem(i,j,QTableWidgetItem(v))
        if self.rows: self.table.selectRow(0)

    def apply_selected(self):
        i=self.table.currentRow()
        if not self.settings or not 0<=i<len(self.rows): return
        try:
            r=self.rows[i]; raw=dict(self.settings['train' if r['scenario']==TRAIN.name else 'validation'])
            raw['plant']=Plant(**raw['plant']); scenario=Scenario(**raw)
            self.on_apply([float(r[k]) for k in ['Kp','Ki','Kd']],scenario)
        except Exception as exc: QMessageBox.warning(self,'PID aktarılamadı',str(exc))

    def show_graph(self):
        name=self.graphs.currentData(); self.pix=QPixmap(str(self.folder/name)) if name and self.folder else QPixmap(); self.fit_graph()

    def fit_graph(self):
        if self.pix.isNull(): self.image.clear(); self.image.setText('Grafik yok'); return
        self.image.setPixmap(self.pix.scaled(max(1,self.image.width()),max(1,self.image.height()),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'pix'): QTimer.singleShot(0,self.fit_graph)


class OptimizationTab(QWidget):
    def __init__(self,on_results,get_scenario):
        super().__init__(); self.on_results=on_results; self.get_scenario=get_scenario; self.output=None; self.cancelled=False
        layout=QVBoxLayout(self)
        layout.addWidget(note('Eğitim modeli seçilebilir; ayrı doğrulama senaryosu sabit kalır. Her algoritma aynı FEs bütçesini kullanır.'))
        split=QSplitter(Qt.Orientation.Horizontal); layout.addWidget(split,1)
        left=QWidget(); left_layout=QVBoxLayout(left)
        group=QGroupBox('Deney ayarları'); form=QFormLayout(group)
        self.budget=QSpinBox(); self.budget.setRange(10,30000); self.budget.setSingleStep(60); self.budget.setValue(1800)
        self.seed=QSpinBox(); self.seed.setRange(0,2147483647); self.seed.setValue(42)
        self.population=QSpinBox(); self.population.setRange(5,500); self.population.setValue(60)
        self.population.valueChanged.connect(self.budget.setSingleStep)
        self.de_engine=QComboBox(); self.de_engine.addItems(['SciPy DE','NumPy DE']); self.de_engine.setCurrentIndex(1); form.addRow('DE motoru',self.de_engine)
        self.nsga_engine=QComboBox(); self.nsga_engine.addItems(['pymoo NSGA-II','NumPy NSGA-II']); self.nsga_engine.setCurrentIndex(1); form.addRow('NSGA-II motoru',self.nsga_engine)
        self.source=QComboBox(); self.source.addItems(['Varsayılan nominal model','Simülasyon sekmesindeki mevcut model']); form.addRow('Eğitim modeli',self.source)
        form.addRow('Popülasyon (NP)',self.population); form.addRow('MaxFEs (her yöntem)',self.budget); form.addRow('Rastgelelik tohumu',self.seed); left_layout.addWidget(group)
        dg=QGroupBox('DE operatörleri'); df=QFormLayout(dg)
        self.factor=spin(.7,.01,2,.05,3); self.de_cr=spin(.9,0,1,.05,3)
        df.addRow('Mutasyon katsayısı F',self.factor); df.addRow('Çaprazlama CR',self.de_cr); left_layout.addWidget(dg)
        ng=QGroupBox('NSGA-II operatörleri'); nf=QFormLayout(ng)
        self.nsga_cr=spin(.9,0,1,.05,3); self.eta_c=spin(20,1,100,1); self.eta_m=spin(20,1,100,1); self.mutation=spin(1/3,0,1,.05,10)
        for name,box in [('SBX olasılığı',self.nsga_cr),('SBX dağılım indeksi',self.eta_c),('Mutasyon dağılım indeksi',self.eta_m),('Gen başına mutasyon',self.mutation)]: nf.addRow(name,box)
        left_layout.addWidget(ng); left_layout.addWidget(note('MaxFEs, NP değerinin tam katı ve en az 2 × NP olmalı.'))
        buttons=QHBoxLayout(); self.start=QPushButton('Deneyi başlat'); self.start.setObjectName('primary'); self.start.clicked.connect(self.run)
        self.stop=QPushButton('Durdur'); self.stop.setEnabled(False); self.stop.clicked.connect(self.cancel)
        buttons.addWidget(self.start,1); buttons.addWidget(self.stop); left_layout.addLayout(buttons); left_layout.addStretch()
        scroll=QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(left); scroll.setMinimumWidth(340); split.addWidget(scroll)
        right=QWidget(); rl=QVBoxLayout(right); split.addWidget(right); split.setStretchFactor(1,1); split.setSizes([390,850])
        self.progress=QProgressBar(); self.progress.setRange(0,3600); self.progress.setValue(0); rl.addWidget(self.progress)
        self.status=QLabel('Hazır.'); self.status.setWordWrap(True); rl.addWidget(self.status)
        self.figure=Figure(figsize=(8,6),layout='constrained'); self.canvas=FigureCanvasQTAgg(self.figure)
        self.conv,self.pareto=self.figure.subplots(2,1); rl.addWidget(NavigationToolbar2QT(self.canvas,right)); rl.addWidget(self.canvas,1)
        self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(145); self.log.setMaximumBlockCount(1000); rl.addWidget(self.log)
        self.inputs=(self.seed,self.budget,self.source,self.de_engine,self.nsga_engine,self.population,self.factor,self.de_cr,self.nsga_cr,self.eta_c,self.eta_m,self.mutation)
        self.buffer=b''; self.reset_charts()
        self.process=QProcess(self); self.process.setWorkingDirectory(str(ROOT)); self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read); self.process.finished.connect(self.finished); self.process.errorOccurred.connect(self.error)

    def reset_charts(self):
        self.conv.clear(); self.pareto.clear(); self.series={'de':([],[]),'multi':([],[])}
        self.lines={key:self.conv.plot([],[],label=label,color=color)[0] for key,label,color in [('de','DE','#087f8c'),('multi','NSGA-II','#d97706')]}
        self.conv.set(xlabel='FEs (algoritma başına)',ylabel='En iyi ağırlıklı J',title='Canlı yakınsama'); self.conv.set_yscale('log'); self.conv.legend(fontsize=8); self.conv.grid(alpha=.2)
        self.points=self.pareto.scatter([],[],s=22,color='#087f8c'); self.pareto.set(xlabel='f1 = MAE / 90',ylabel='f2 = TV / 100',title='Canlı cephe • değerlendirilen baskın olmayan adaylar'); self.pareto.grid(alpha=.2)
        self.canvas.draw_idle()

    def busy(self,state):
        self.start.setEnabled(not state); self.stop.setEnabled(state)
        for field in self.inputs: field.setEnabled(not state)

    def run(self):
        npop,budget=self.population.value(),self.budget.value()
        if budget<2*npop or budget%npop:
            QMessageBox.warning(self,'Geçersiz bütçe','MaxFEs, NP değerinin tam katı ve en az 2 × NP olmalı.'); return
        try:
            scenario=TRAIN if self.source.currentIndex()==0 else self.get_scenario(); simulate(BASELINE,scenario)
        except Exception as exc:
            QMessageBox.warning(self,'Geçersiz eğitim modeli',str(exc)); return
        try:
            self.output=ROOT/'results_gui'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); self.output.mkdir(parents=True,exist_ok=False)
            snapshot=self.output/'input_scenario.json'; snapshot.write_text(json.dumps(asdict(scenario),ensure_ascii=False,indent=2),encoding='utf-8')
        except OSError as exc:
            QMessageBox.warning(self,'Kayıt hatası',str(exc)); return
        self.cancelled=False; self.buffer=b''; self.log.clear(); self.reset_charts(); self.busy(True)
        self.progress.setRange(0,2*budget); self.progress.setValue(0); self.status.setText('DE hazırlanıyor…')
        env=QProcessEnvironment.systemEnvironment(); env.insert('PYTHONIOENCODING','utf-8'); self.process.setProcessEnvironment(env)
        args=['-X','utf8','-u',str(ROOT/'experiment.py'),'--multi',('nsga2' if self.nsga_engine.currentIndex()==0 else 'numpy'),'--de-engine',('scipy' if self.de_engine.currentIndex()==0 else 'numpy'),'--budget',str(budget),'--seed',str(self.seed.value()),'--out',str(self.output),'--scenario-json',str(snapshot),'--progress']
        for key,field in [('--population',self.population),('--factor',self.factor),('--de-cr',self.de_cr),('--nsga-cr',self.nsga_cr),('--eta-c',self.eta_c),('--eta-m',self.eta_m),('--mutation',self.mutation)]: args.extend([key,str(field.value())])
        self.process.start(str(Path(sys.executable).with_name('python.exe')) if sys.platform=='win32' and Path(sys.executable).name.lower()=='pythonw.exe' else sys.executable,args)

    def update_front(self,front,final=False):
        import numpy as np
        xy=np.asarray(front,float).reshape(-1,2); self.points.set_offsets(xy)
        if len(xy):
            # Scatter değişince eksenleri doğrudan yeni cepheye göre ayarla.
            for j,set_lim in enumerate((self.pareto.set_xlim,self.pareto.set_ylim)):
                lo,hi=float(xy[:,j].min()),float(xy[:,j].max()); margin=max((hi-lo)*.08,abs(hi)*.03,1e-6); set_lim(lo-margin,hi+margin)
        if final: self.pareto.set_title('Nihai NSGA-II Pareto cephesi')

    def handle_line(self,line):
        if not line.startswith('@PROGRESS '):
            if line: self.log.appendPlainText(line)
            return
        try:
            e=json.loads(line[len('@PROGRESS '):]); stage=e['stage']
            if stage=='final_front':
                self.update_front(e['front'],True); self.status.setText('FEs tamamlandı; sonuç dosyaları hazırlanıyor…'); self.progress.setValue(self.progress.maximum())
            else:
                fes,budget=e['fes'],e['budget']; xx,yy=self.series[stage]; xx.append(fes); yy.append(max(e['best'],1e-15)); self.lines[stage].set_data(xx,yy)
                self.conv.relim(); self.conv.autoscale_view(); self.progress.setValue(fes+(budget if stage=='multi' else 0))
                self.status.setText(f"{'DE' if stage=='de' else 'NSGA-II'}: {fes}/{budget} FEs  |  En iyi J: {e['best']:.6g}")
                if stage=='multi': self.update_front(e['front'])
            self.canvas.draw_idle()
        except (ValueError,KeyError,TypeError) as exc:
            self.log.appendPlainText(f'İlerleme verisi okunamadı: {exc}')

    def read(self):
        # QProcess paketleri satır veya UTF-8 karakter ortasında bölünebilir.
        self.buffer+=bytes(self.process.readAllStandardOutput())
        lines=self.buffer.split(b'\n'); self.buffer=lines.pop()
        for line in lines: self.handle_line(line.decode('utf-8',errors='replace').rstrip('\r'))

    def cancel(self):
        self.cancelled=True; self.status.setText('Durduruluyor…'); self.process.kill()

    def error(self,error):
        if error==QProcess.ProcessError.FailedToStart:
            self.busy(False); self.status.setText('Süreç başlatılamadı.'); self.log.appendPlainText(self.process.errorString())

    def finished(self,code,status):
        self.read()
        if self.buffer: self.handle_line(self.buffer.decode('utf-8',errors='replace')); self.buffer=b''
        self.busy(False)
        if self.cancelled: self.status.setText('Durduruldu. Eksik çıktılar sonuç olarak yüklenmedi.'); return
        if code==0 and status==QProcess.ExitStatus.NormalExit and (self.output/'metrics.csv').exists():
            self.progress.setValue(self.progress.maximum()); self.status.setText('Deney tamamlandı. Sonuçlar sekmesinden inceleyebilirsin.')
            # Grafikler ekranda kalsın, sonuçları diğer sekmeye yükle.
            self.on_results(self.output)
        else: self.status.setText(f'Deney başarısız (çıkış kodu {code}). Terminal kaydını incele.')


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle('PID Optimization Studio | V2.2'); self.resize(1250,850); self.setMinimumSize(900,650)
        self.setStyleSheet('QMainWindow {background:#f5f7fa;} QGroupBox {font-weight:600; margin-top:10px; padding:10px 6px 6px; border:1px solid #ccd5df; border-radius:6px;} QGroupBox::title {subcontrol-origin:margin; left:10px; padding:0 4px;} QPushButton {padding:8px 12px;} QPushButton#primary {background:#087f8c; color:white; font-weight:600; border-radius:5px;} QPushButton#primary:disabled {background:#94a3b8;} QLabel#summary {padding:12px; background:#e4eef2; color:#183c49; border-radius:5px; font-weight:600;}')
        self.tabs=QTabWidget(); self.setCentralWidget(self.tabs)
        self.simulation=SimulationTab(); self.results=ResultsTab(self.apply_result); self.optimization=OptimizationTab(self.open_results,self.simulation.current_scenario)
        self.tabs.addTab(self.simulation,'1  Simülasyon'); self.tabs.addTab(self.optimization,'2  Optimizasyon'); self.tabs.addTab(self.results,'3  Sonuçlar')
        self.batch=BatchTab(self.open_results,self.simulation.current_scenario); self.tabs.addTab(self.batch,'4  Karşılaştırmalı deneyler')
        self.statusBar().showMessage('Simülasyon • V2.2')

    def apply_result(self,gains,scenario):
        self.simulation.apply_result(gains,scenario); self.tabs.setCurrentWidget(self.simulation)

    def open_results(self,folder):
        self.results.load(folder)

    def closeEvent(self,event):
        if any(p.state()!=QProcess.ProcessState.NotRunning for p in (self.optimization.process,self.batch.process)):
            reply=QMessageBox.question(self,'Deney çalışıyor','Deneyi durdurup uygulamayı kapatalım mı?')
            if reply!=QMessageBox.StandardButton.Yes: event.ignore(); return
            for p in (self.optimization.process,self.batch.process):
                if p.state()!=QProcess.ProcessState.NotRunning: p.kill(); p.waitForFinished(3000)
        event.accept()

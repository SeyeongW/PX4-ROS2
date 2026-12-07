"""Read-only, bounded FC observations. These values never authorize flight."""
import json
import html
import math
import time

from PyQt5 import QtCore, QtWidgets


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _vector(value):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(v) for v in value)


def _text(value):
    return value[:96] if isinstance(value, str) and value else '—'


def _rf_received(packet):
    count = packet.get('radio_rx_bytes')
    return packet.get('transport') == 'telemetry' and type(count) is int and 0 < count <= 10**12


def status_values(packet, received_at, *, now=None, radio=None, execution=False):
    """Age remote durations with LOCAL receipt time; never compare host clocks."""
    now = time.monotonic() if now is None else now
    elapsed = now-received_at if _number(received_at) else math.inf
    p = packet if isinstance(packet, dict) and 0 <= elapsed <= 5. else {}
    values = {key: '—' for key in ('pi', 'usb', 'fc', 'radio', 'system', 'armed', 'mode',
                                  'battery', 'attitude', 'position', 'velocity', 'estimate')}
    def fresh(age, limit):
        return _number(age) and 0 <= age and age+elapsed <= limit
    def vector_text(value):
        return ' / '.join(f'{v:.2f}' for v in value)
    detail = 'FC → Pi → SSH 순수 수신 · RF는 별도 점검 결과 · 비행 승인 아님'
    if execution:
        detail = '기존 실행기 상태 · RF 수신 · 추가 FC 포트 조회 없음 · 비행 승인 아님'
        valid = bool(p) and elapsed <= 2.
        values['pi'] = f'실행기 수신 {elapsed:.1f}초' if valid else '실행기 상태 없음'
        values['fc'] = '실행기 보고' if valid else '미수신'
        if valid and p.get('position_valid') is True and _vector(p.get('position_ned')):
            values['position'] = vector_text(p['position_ned'])+' m'
            values['estimate'] = '실행기 위치 유효 · '+_text(p.get('phase'))
    else:
        rf = p.get('transport') == 'telemetry'
        if rf:
            detail = 'FC → Pi → RF 수신 · SSH는 중계 관리 · 비행 승인 아님'
        live = ((p.get('transport') == 'ssh' or _rf_received(p) and p.get('radio_session_confirmed') is True)
                and p.get('fc_port_state') == 'pass'
                and p.get('connected') is True and fresh(p.get('heartbeat_age_sec'), 2.))
        # FC absence/busy/error is independent of reaching the onboard computer.
        ssh = p.get('ssh_state')
        if ssh is None and p.get('transport') == 'ssh' and p.get('fc_port_state') in ('pass', 'skip'):
            ssh = 'pass'  # Older successful remote protocol packets.
        values['pi'] = (f"연결 · SSH {'관리' if rf else '수신'} {elapsed:.1f}초" if ssh == 'pass' else
                        'SSH 조회 실패' if ssh == 'fail' else '수신 대기')
        values['usb'] = ('인식 · 사용 중' if p.get('fc_port_state') == 'skip' else
                         '인식됨' if p.get('fc_port_state') == 'pass' else '미확인')
        values['fc'] = ('연결 · '+('RF ' if rf else '')+'HB '+f"{p['heartbeat_age_sec']+elapsed:.1f}초" if live else
                        '포트 점유 / 조회 대기' if p.get('fc_port_state') == 'skip' else '미수신 / 오래됨')
        if p:
            detail += '\n'+_text(p.get('detail'))+'\n'+_text(p.get('device'))
            detail += '\n'+_text(p.get('firmware'))+' / '+_text(p.get('mavtype'))
            detail += f" · RX {p.get('rx_bytes', 0)} B / TX 0 B"
            if rf:
                detail += '\nRF '+_text(p.get('telemetry_device'))+f" / {p.get('telemetry_baud')} baud"
                detail += ' · 중계 '+_text(p.get('remote_bridge_state'))
        if live:
            values['armed'] = 'ARMED' if p.get('armed') is True else 'DISARMED' if p.get('armed') is False else '—'
            values['system'] = _text(p.get('system_status')).removeprefix('MAV_STATE_')
            values['mode'] = _text(p.get('mode'))
            battery = p.get('battery')
            if isinstance(battery, dict) and fresh(battery.get('age_sec'), 5.):
                parts = [f'{battery[k]:.1f} {unit}' for k, unit in (('voltage_v','V'),('current_a','A'))
                         if _number(battery.get(k)) and battery[k] >= 0]
                remaining = battery.get('remaining_pct')
                if _number(remaining) and 0 <= remaining <= 100: parts.append(f'{remaining:g}%')
                values['battery'] = ' · '.join(parts) or '—'
            attitude = p.get('attitude')
            if isinstance(attitude, dict) and fresh(attitude.get('age_sec'), 1.):
                angles = [attitude.get(k) for k in ('roll_deg','pitch_deg','yaw_deg')]
                if _vector(angles): values['attitude'] = ' / '.join(f'{v:.1f}' for v in angles)+' °'
            position = p.get('position')
            horizontal = p.get('horizontal_valid') is True and fresh(p.get('estimator_age_sec'), 2.)
            values['estimate'] = '수평 추정 유효' if horizontal else '수평 추정 무효 / 미수신'
            if isinstance(position, dict):
                reset = position.get('reset_counter')
                if type(reset) is int and 0 <= reset <= 255:
                    values['estimate'] += f' · 리셋 {reset}'
                if (horizontal and position.get('valid') is True and position.get('frame') == 'LOCAL_NED'
                        and fresh(position.get('age_sec'), .5) and _vector(position.get('xyz_m'))
                        and _vector(position.get('velocity_m_s'))):
                    values['position'] = vector_text(position['xyz_m'])+' m'
                    values['velocity'] = vector_text(position['velocity_m_s'])+' m/s'
            if p.get('reset_changed') is True: values['estimate'] += ' · 변경 관측'
    radio = radio if isinstance(radio, dict) else {}
    stamp = radio.get('checked_at')
    age = now-stamp if _number(stamp) else math.inf
    if 0 <= age < math.inf and radio.get('state') in ('pass','fail'):
        values['radio'] = ('마지막 점검 확인' if radio['state']=='pass' else '마지막 점검 실패')+f' · {age:.0f}초 전'
    else: values['radio'] = '미점검'
    if not execution and p.get('transport') == 'telemetry':
        current = (f"RF 조회 수신 {p['radio_rx_bytes']} B · {elapsed:.1f}초 전" if _rf_received(p) else
                   'RF 중계 실패' if p.get('remote_bridge_state') == 'fail' else 'RF 수신 대기')
        values['radio'] = current + (' · '+values['radio'] if values['radio'] != '미점검' else '')
    return values, detail


class StationStatusPanel(QtWidgets.QFrame):
    def __init__(self):
        super().__init__()
        self.setProperty('role', 'panel')
        self.setMinimumHeight(84)
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(8,6,8,6);layout.setSpacing(4)
        self.title=QtWidgets.QLabel('기체 · MAVLink');layout.addWidget(self.title)
        self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        body=QtWidgets.QWidget();grid=QtWidgets.QGridLayout(body)
        grid.setContentsMargins(0,0,0,0);grid.setHorizontalSpacing(8);grid.setVerticalSpacing(2)
        self.values={}
        self._observations={}
        self._device=None
        self._transport=None
        self._execution=False
        rows=[(('pi','온보드 SSH'),('usb','FC USB')), (('fc','MAVLink'),('radio','RF 수신 / 점검')),
              (('system','FC 상태'),('armed','ARM')), (('mode','비행 모드'),('battery','배터리')),
              (('attitude','자세 R/P/Y'),), (('position','위치 N/E/D'),),
              (('velocity','속도 N/E/D'),), (('estimate','위치 추정'),)]
        for row, pairs in enumerate(rows):
            for column,(key,label) in enumerate(pairs):
                name=QtWidgets.QLabel(label);name.setProperty('role','muted')
                value=QtWidgets.QLabel('—');value.setTextFormat(QtCore.Qt.PlainText)
                value.setWordWrap(True);value.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred)
                value.setAccessibleName(label);self.values[key]=value
                grid.addWidget(name,row,column*2)
                grid.addWidget(value,row,column*2+1,1,3 if len(pairs)==1 else 1)
        grid.setColumnStretch(1,1);grid.setColumnStretch(3,1);grid.setRowStretch(len(rows),1)
        self.scroll.setWidget(body);layout.addWidget(self.scroll)

    def update_status(self, packet, received_at, *, radio=None, execution=False, detail=''):
        values,tooltip=status_values(packet,received_at,radio=radio,execution=execution)
        device=packet.get('device') if isinstance(packet,dict) else None
        transport=packet.get('transport') if isinstance(packet,dict) else None
        if (execution != self._execution
                or device and self._device and device != self._device
                or transport and self._transport and transport != self._transport):
            self._observations.clear()
        self._execution=execution
        if device: self._device=device
        if transport: self._transport=transport
        if not execution:
            self._show_observations(values,packet,received_at)
        for key,label in self.values.items():
            if label.text()!=values[key]: label.setText(values[key])
        self.title.setText('기체 · 실행기 RF 상태' if execution else
                          '기체 · MAVLink / '+('RF' if self._transport=='telemetry' else 'SSH')
                          +(' · 조회 종료 대기' if '종료 대기' in detail else ''))
        self.setToolTip('<qt>'+html.escape(tooltip+('\n'+detail if detail else '')).replace('\n','<br>')+'</qt>')

    def _show_observations(self, values, packet, received_at):
        """Keep display-only history; never put it back into monitor/flight data."""
        now=time.monotonic()
        p=packet if isinstance(packet,dict) else {}
        elapsed=now-received_at if _number(received_at) else math.inf
        current=p if 0<=elapsed<=5. else {}
        ssh=current.get('ssh_state')
        if ssh is None and current.get('transport')=='ssh' and current.get('fc_port_state') in ('pass','skip'):
            ssh='pass'
        link_results={
            'pi':{'pass':'SSH 응답','fail':'SSH 조회 실패'}.get(ssh),
            'usb':{'pass':'USB 확인','skip':'USB 확인 · 사용 중',
                   'fail':'FC 확인 실패'}.get(current.get('fc_port_state'))}
        for key,result in link_results.items():
            if result:
                self._observations[key]=(result,received_at)
            else:
                previous=self._observations.get(key)
                if previous and now>=previous[1]:
                    values[key]=f'이전 {previous[0]} · {now-previous[1]:.1f}초 전'
        if _rf_received(current):
            self._observations['radio']=(f"RF 조회 수신 {current['radio_rx_bytes']} B",received_at)
        elif not current and self._transport=='telemetry':
            previous=self._observations.get('radio')
            if previous and now>=previous[1]:
                history=f'이전 {previous[0]} · {now-previous[1]:.1f}초 전'
                values['radio']=history+(' · '+values['radio'] if values['radio']!='미점검' else '')
        ages={key:p.get('heartbeat_age_sec') for key in ('system','armed','mode')}
        for key,source in (('battery','battery'),('attitude','attitude'),
                           ('position','position'),('velocity','position')):
            item=p.get(source)
            ages[key]=item.get('age_sec') if isinstance(item,dict) else None
        for key,age in ages.items():
            if values[key]!='—' and _number(age) and age>=0 and 0<=elapsed<=5.:
                self._observations[key]=(values[key],received_at-age)
            previous=self._observations.get(key)
            if previous and 0<=now-previous[1]:
                age=now-previous[1]
                if values[key]=='—':
                    values[key]=f'{previous[0]} · 이전 {age:.1f}초 전'
                elif key in ('battery','attitude','position','velocity'):
                    values[key]+=f' · {age:.1f}초 전'
        hb=p.get('heartbeat_age_sec')
        if ((p.get('transport')=='ssh' or _rf_received(p) and p.get('radio_session_confirmed') is True)
                and p.get('fc_port_state')=='pass'
                and p.get('connected') is True and _number(hb) and hb>=0
                and 0<=elapsed and hb+elapsed<=2.):
            self._observations['heartbeat']=('',received_at-hb)
        previous=self._observations.get('heartbeat')
        if previous and not values['fc'].startswith('연결') and now>=previous[1]:
            recent=f'최근 HB {now-previous[1]:.1f}초 전'
            if ssh=='fail' or current.get('fc_port_state')=='fail':
                values['fc']+=' · '+recent
            else:
                values['fc']=recent+' · 재조회 대기'


class LiveStatusMonitor(QtCore.QObject):
    """One bounded child at a time; handoff runs only after successful close."""
    changed=QtCore.pyqtSignal()
    stopped=QtCore.pyqtSignal()

    def __init__(self, parent=None, command=None):
        super().__init__(parent)
        self.command=command
        self.packet=self.received_at=None
        self.detail='FC 조회 대기'
        self.next_poll=0.
        self._buffer=b'';self._pending=None;self._closed=False;self._failed=False
        self._received_current=False
        self.process=QtCore.QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(lambda:self.process.readAllStandardError())
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.deadline=QtCore.QTimer(self);self.deadline.setSingleShot(True)
        self.deadline.timeout.connect(lambda:self._fail('FC 조회 시간 초과'))
        self.kill_timer=QtCore.QTimer(self);self.kill_timer.setSingleShot(True)
        self.kill_timer.timeout.connect(self.process.kill)
        self.wait_deadline=QtCore.QTimer(self);self.wait_deadline.setSingleShot(True)
        self.wait_deadline.timeout.connect(self._handoff_timeout)

    @property
    def running(self): return self.process.state()!=QtCore.QProcess.NotRunning

    @property
    def pending(self): return self._pending is not None

    def advance(self, blocked):
        if not self.command or self._closed or blocked or self.running or self.pending or time.monotonic()<self.next_poll:
            return False
        self._buffer=b'';self._failed=False;self._received_current=False
        self.detail='FC 순수 수신 조회 중'
        self.deadline.start(10000)
        self.process.start(self.command[0],self.command[1:])
        return True

    def accept(self, packet):
        if (self._closed or self._failed or not isinstance(packet,dict) or packet.get('event')!='fc_status'
                or packet.get('transport') not in ('ssh','telemetry') or type(packet.get('tx_bytes')) is not int
                or packet['tx_bytes']!=0 or packet.get('fc_port_state') not in ('pass','skip','fail')
                or type(packet.get('rx_bytes')) is not int or not 0<=packet['rx_bytes']<=10**12):
            return
        if packet['transport']=='telemetry' and (type(packet.get('radio_rx_bytes')) is not int
                or not 0<=packet['radio_rx_bytes']<=10**12
                or type(packet.get('radio_session_confirmed')) is not bool
                or packet.get('remote_bridge_state') not in ('ready','closed','fail','unknown')):
            return
        self.packet=dict(packet);self.received_at=time.monotonic();self._received_current=True
        self.detail=_text(packet.get('detail'));self.changed.emit()

    def feed(self, data):
        if len(self._buffer)+len(data)>65536:
            self._fail('FC 응답이 너무 큽니다');return
        self._buffer+=data
        while b'\n' in self._buffer:
            line,self._buffer=self._buffer.split(b'\n',1)
            try: packet=json.loads(line,parse_constant=lambda _:None)
            except (ValueError,UnicodeDecodeError): continue
            self.accept(packet)

    def _read(self):
        while self.process.bytesAvailable():
            self.feed(bytes(self.process.read(min(4096,self.process.bytesAvailable()))))

    def wait_for_idle(self, callback):
        if self._closed or self.pending or not self.running: return False
        self._pending=callback;self.detail='FC 조회 종료 대기 · 포트 반납 후 진행'
        # The remote read takes 3 s itself; SSH startup must fit the existing
        # whole-query deadline too. A click never extends that deadline.
        self.wait_deadline.start(max(1,self.deadline.remainingTime()));self.changed.emit();return True

    def cancel_pending(self):
        self._pending=None;self.wait_deadline.stop()

    def _handoff_timeout(self):
        self.cancel_pending();self.detail='FC 조회 종료 대기 초과 · 다시 요청하세요';self.changed.emit()

    def _fail(self, detail):
        self._failed=True;self.packet=self.received_at=None;self.detail=detail
        self.cancel_pending();self.deadline.stop()
        if self.running: self.process.terminate();self.kill_timer.start(2000)
        self.changed.emit()

    def _error(self, error):
        if error==QtCore.QProcess.FailedToStart:
            self._fail('FC 조회 프로그램 실행 실패');self.next_poll=time.monotonic()+1.;self.stopped.emit()

    def _finished(self, code, status):
        self._read()  # QProcess retains the last JSONL after finished.
        self.deadline.stop();self.kill_timer.stop();self.wait_deadline.stop()
        callback=self._pending;self._pending=None
        normal=code==0 and status==QtCore.QProcess.NormalExit and not self._failed and self._received_current
        if not normal:
            # Preserve only this query's explicit failure, never stale successful
            # measurements, so a local SSH error remains visible after exit.
            if not (self._received_current and isinstance(self.packet,dict)
                    and self.packet.get('fc_port_state')=='fail'):
                self.packet=self.received_at=None
            self.detail='FC 조회 종료 오류 · 재조회 대기'
        self.next_poll=time.monotonic()+1.
        self.changed.emit();self.stopped.emit()
        if normal and not self._closed and callback is not None: callback()

    def close(self):
        self._closed=True;self.cancel_pending();self.deadline.stop()
        if self.running: self.process.terminate();self.kill_timer.start(2000)

    def shutdown_after_event_loop(self):
        self.close()
        if self.running and not self.process.waitForFinished(2000):
            self.process.kill();self.process.waitForFinished(1000)

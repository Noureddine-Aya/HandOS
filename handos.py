"""HandOS: single-camera, multi-mode interface."""
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyautogui
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QFrame, QMessageBox, QFileDialog, QSizePolicy
)
from collect_gestures import extract_features
from gesture_features import build_features
from tracking_engine import OneEuroFilter

BASE = Path(__file__).resolve().parent
W, H = 1000, 650
MODES = {
    "AI": ("Reconnaissance IA", "Montre une ou deux mains : geste et confiance."),
    "MOUSE": ("Souris virtuelle", "Pince pouce-index pour cliquer, maintiens pour glisser. Pouce-majeur : clic droit. Deux doigts : scroll."),
    "KEYBOARD": ("Clavier virtuel", "Pointe une touche et reste immobile 0,8 s. Quitte la touche pour la repeter."),
    "CANVAS": ("Air Canvas", "Index leve : dessiner. Index + majeur : choisir une couleur en haut."),
    "3D": ("Studio 3D", "Pouce-index : deplacer. Pouce-majeur : tourner. Deux doigts : zoomer."),
    "CALIBRATION": ("Calibration", "Pointe le coin haut-gauche, puis le coin bas-droite de ta zone confortable.")
}
COLORS = {"Left": (160, 240, 110), "Right": (230, 150, 210)}
PALETTE = [("BLEU", (255, 130, 30)), ("VERT", (80, 230, 80)), ("ROUGE", (65, 65, 245)),
           ("JAUNE", (40, 220, 255)), ("ROSE", (220, 90, 240)), ("GOMME", (60, 60, 60))]
VERTICES = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                     [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=float)
FACES = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[0,3,7,4]]
FACE_COLORS = [(160,100,25),(240,150,50),(120,80,20),(240,185,95),(200,125,50),(175,140,65)]


def text(frame, value, x, y, color=(245,245,245), size=.65, thickness=1):
    cv2.putText(frame, str(value), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, thickness, cv2.LINE_AA)


def panel(frame, a, b, color=(20,24,31), alpha=.86):
    layer = frame.copy()
    cv2.rectangle(layer, a, b, color, -1)
    cv2.addWeighted(layer, alpha, frame, 1-alpha, 0, frame)


def clamp(v, a, b):
    return max(a, min(b, v))


class HandState:
    def __init__(self, landmarks, side, width, height, filters, now):
        self.lm = landmarks
        self.side = side
        self.raw = np.array([(p.x, p.y) for p in landmarks])
        self.cursor = np.array([filters[0].update(landmarks[8].x, now),
                                filters[1].update(landmarks[8].y, now)])
        p = self.raw * [width, height]
        palm = max(np.linalg.norm(p[0]-p[9]), 1.0)
        self.left = np.linalg.norm(p[4]-p[8])/palm
        self.right = np.linalg.norm(p[4]-p[12])/palm
        self.fingers = [landmarks[i].y < landmarks[i-2].y for i in (8,12,16,20)]
        self.peace = self.fingers[0] and self.fingers[1] and not any(self.fingers[2:])
        self.pointing = self.fingers[0] and not any(self.fingers[1:])
        self.frame_size = (width,height)


class HandOS(QWidget):
    def __init__(self, use_camera=True):
        super().__init__()
        self.setWindowTitle("HandOS | Unified V2 - Gesture Menu")
        self.resize(1340, 830)
        self.mode = "AI"
        self.menu_active = False
        self.menu_hold_start = None
        self.menu_hover = None
        self.menu_hover_start = 0.0
        self.menu_cursor = None
        self.menu_progress = 0.0
        self.menu_cooldown_until = 0.0
        self.menu_open_progress = 0.0
        self.mouse_arm_started = None
        self.mouse_arm_ready = False
        self.cap = None
        self.hands = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1,
                    min_detection_confidence=.6, min_tracking_confidence=.6)
        self.model = joblib.load(BASE/"gesture_model_v2.pkl")
        self.model.n_jobs = 1
        self.history = {side: deque(maxlen=5) for side in COLORS}
        self.filters = {}
        self.current_hand = None
        self.active_side = None
        self.calibration = self.load_calibration()
        self.cal_corners = []
        self.canvas = np.zeros((H,W,3), dtype=np.uint8)
        self.ink = np.zeros((H,W), dtype=np.uint8)
        self.ink_color = 0
        self.previous_draw = None
        self.typed = ""
        self.hover_key = None
        self.hover_since = 0
        self.hover_fired = False
        self.last_key = None
        self.last_key_time = 0
        self.mouse_armed = False
        self.mouse_state = None
        self.mouse_started = 0
        self.dragging = False
        self.scroll_anchor = None
        self.screen_size = pyautogui.size()
        pyautogui.PAUSE = .01
        self.cube_reset()
        self.last_frame_time = time.monotonic()
        self.fps = 0.
        self.viewport = (0,0,W,H)
        self.setup_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        if use_camera:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.status.setText("Webcam indisponible. Ferme les autres modules.")
            else:
                self.timer.start(16)

    def setup_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(18,18,18,18)
        root.setSpacing(16)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(265)
        menu = QVBoxLayout(sidebar)
        menu.setContentsMargins(20,20,20,20)
        menu.setSpacing(10)
        brand = QLabel("HandOS")
        brand.setObjectName("brand")
        menu.addWidget(brand)
        tag = QLabel("Une camera · Six modes")
        tag.setObjectName("muted")
        menu.addWidget(tag)
        gesture_hint = QLabel("Menu gestuel : deux paumes ouvertes, ou une paume sur MENU.")
        gesture_hint.setWordWrap(True)
        gesture_hint.setObjectName("muted")
        menu.addWidget(gesture_hint)
        menu.addSpacing(12)
        self.mode_buttons = {}
        for i, (mode,(name,_)) in enumerate(MODES.items(),1):
            btn = QPushButton(f"{i}   {name}")
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked=False, m=mode: self.set_mode(m))
            menu.addWidget(btn)
            self.mode_buttons[mode] = btn
            shortcut = QShortcut(QKeySequence(str(i)), self)
            shortcut.activated.connect(lambda m=mode: self.set_mode(m))
        menu.addStretch()
        self.action_btn = QPushButton("Reinitialiser")
        self.action_btn.clicked.connect(self.mode_action)
        menu.addWidget(self.action_btn)
        self.secondary_btn = QPushButton("Sauvegarder le dessin")
        self.secondary_btn.clicked.connect(self.save_canvas)
        menu.addWidget(self.secondary_btn)
        menu.addWidget(QLabel("Echap : desactiver la souris"))
        root.addWidget(sidebar)
        main = QVBoxLayout()
        main.setSpacing(12)
        self.heading = QLabel("")
        self.heading.setObjectName("heading")
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setObjectName("muted")
        main.addWidget(self.heading)
        main.addWidget(self.hint)
        self.video = QLabel("Chargement de la webcam...")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(540,350)
        self.video.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.video.setObjectName("video")
        main.addWidget(self.video,1)
        self.status = QLabel("Pret")
        self.status.setObjectName("status")
        main.addWidget(self.status)
        root.addLayout(main,1)
        self.setStyleSheet("""
            QWidget { background:#0c111b; color:#eef2ff; font-family:Segoe UI; font-size:14px; }
            #sidebar { background:#121b2a; border:1px solid #243247; border-radius:16px; }
            #sidebar QLabel { background:transparent; }
            #brand { font-size:34px; font-weight:700; color:#6ee7b7; }
            #heading { font-size:26px; font-weight:650; }
            #muted { color:#a1afc5; }
            #video { background:#05080d; border:1px solid #283850; border-radius:12px; }
            #status { color:#6ee7b7; padding:6px; }
            QPushButton { text-align:left; padding:13px 12px; border:1px solid #27384e;
                background:#1a2638; border-radius:9px; font-weight:500; }
            QPushButton:hover { background:#25374e; }
            QPushButton:checked { background:#11483f; color:#c1f9e2; border:1px solid #39a88a; }
        """)
        escape = QShortcut(QKeySequence("Esc"), self)
        escape.activated.connect(self.escape_action)
        self.set_mode("AI")

    def escape_action(self):
        if self.menu_active:
            self.close_gesture_menu()
        else:
            self.disarm_mouse()

    def load_calibration(self):
        try:
            data = json.loads((BASE/"calibration.json").read_text(encoding="utf-8"))
            if (0 <= data["x_min"] < data["x_max"] <= 1 and
                    0 <= data["y_min"] < data["y_max"] <= 1 and
                    data["x_max"]-data["x_min"] > .08 and data["y_max"]-data["y_min"] > .08):
                return data
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return {"x_min":.20,"x_max":.80,"y_min":.20,"y_max":.80}

    def set_mode(self, mode):
        self.disarm_mouse()
        self.menu_active = False
        self.menu_hold_start = None
        self.menu_hover = None
        self.menu_cursor = None
        self.menu_progress = 0.
        self.menu_open_progress = 0.
        self.menu_cooldown_until = time.monotonic() + .8
        self.mode = mode
        self.previous_draw = None
        self.hover_key = None
        self.hover_fired = False
        self.cube_prev = None
        self.cube_mode = "WAITING"
        self.cal_corners = []
        self.current_hand = None
        for key, button in self.mode_buttons.items():
            button.setChecked(key == mode)
        self.heading.setText(MODES[mode][0])
        self.hint.setText(MODES[mode][1])
        self.action_btn.setVisible(mode != "AI")
        self.action_btn.setText("Activer la souris" if mode == "MOUSE" else
            "Capturer le coin haut-gauche" if mode == "CALIBRATION" else "Reinitialiser")
        self.secondary_btn.setVisible(mode == "CANVAS")

    def menu_trigger_rect(self):
        ox,oy,vw,vh=self.viewport
        return (max(ox+4,ox+vw-172),max(54,oy+12),
                ox+vw-12,max(54,oy+12)+54)

    def gesture_menu_buttons(self):
        items=[]
        for i,(mode,(name,_)) in enumerate(MODES.items()):
            x=155+(i%2)*350
            y=150+(i//2)*105
            items.append((mode,name,x,y,340,94))
        items.append(("BACK","Retour",155,470,690,80))
        return items

    def close_gesture_menu(self):
        self.menu_active=False
        self.menu_hold_start=None
        self.menu_hover=None
        self.menu_cursor=None
        self.menu_progress=0.
        self.menu_open_progress=0.
        self.menu_cooldown_until=time.monotonic()+1.0

    def update_gesture_menu(self, tracked, hand, now):
        # An open palm on the on-camera MENU button, or two open palms
        # anywhere, must be held for 1 second to enter the menu.
        if not self.menu_active:
            trigger=False
            if now >= self.menu_cooldown_until:
                x1,y1,x2,y2=self.menu_trigger_rect()
                trigger=any(
                    all(h.fingers) and x1<=self.canvas_point(*h.cursor)[0]<=x2
                    and y1<=self.canvas_point(*h.cursor)[1]<=y2
                    for h in tracked
                ) or (len(tracked)>=2 and all(all(h.fingers) for h in tracked))
            if not trigger:
                self.menu_hold_start=None
                self.menu_open_progress=0.
                return False
            if self.menu_hold_start is None:
                self.menu_hold_start=now
            self.menu_open_progress=min((now-self.menu_hold_start)/1.0,1.)
            # Suspend mouse, drawing, rotation etc. while opening.
            self.release_mouse()
            self.previous_draw=None
            self.cube_prev=None
            self.hover_key=None
            self.hover_fired=False
            if self.menu_open_progress>=1.:
                self.disarm_mouse()
                self.menu_active=True
                self.menu_hold_start=None
                self.menu_hover=None
                self.menu_cursor=None
                self.menu_progress=0.
            return True

        self.menu_open_progress=0.
        self.menu_cursor=None
        selected=None
        # Only a pointing index can select. Moving away or changing pose
        # cancels the dwell, so an open palm cannot click through.
        pointer=hand if hand is not None and hand.pointing else next(
            (h for h in tracked if h.pointing),None)
        if pointer is not None and self.inside_calibration(pointer.cursor):
            nx,ny=self.calibrated(pointer.cursor)
            px=int(155+nx*689); py=int(150+ny*399)
            self.menu_cursor=(px,py)
            for code,name,x,y,w,h in self.gesture_menu_buttons():
                if x<=px<x+w and y<=py<y+h:
                    selected=code
                    break
        if selected != self.menu_hover:
            self.menu_hover=selected
            self.menu_hover_start=now
        self.menu_progress=0.
        if selected is not None:
            self.menu_progress=min((now-self.menu_hover_start)/.85,1.)
            if self.menu_progress>=1.:
                if selected=="BACK":
                    self.close_gesture_menu()
                else:
                    self.set_mode(selected)
                    self.status.setText(f"Mode active: {MODES[selected][0]}")
        return True

    def draw_gesture_menu(self,frame):
        if not self.menu_active:
            x1,y1,x2,y2=self.menu_trigger_rect()
            panel(frame,(x1,y1),(x2,y2),(25,41,49),alpha=.92)
            cv2.rectangle(frame,(x1,y1),(x2,y2),(110,230,170),1,cv2.LINE_AA)
            text(frame,"MENU",x1+16,y1+34,(165,250,205),.8,2)
            if self.menu_open_progress>0:
                cv2.rectangle(frame,(x1+2,y2-5),
                    (x1+2+int((x2-x1-4)*self.menu_open_progress),y2-2),(110,240,150),-1)
            return
        panel(frame,(115,76),(885,595),(16,23,35),alpha=.94)
        text(frame,"CHOISIR UNE FONCTION",155,110,(160,240,175),.8,2)
        text(frame,"Pointe une tuile et maintiens 0.85 s",155,135,(230,237,245),.58)
        for code,name,x,y,w,h in self.gesture_menu_buttons():
            color=(47,60,76)
            if code==self.mode: color=(43,90,68)
            if code==self.menu_hover: color=(45,142,99)
            cv2.rectangle(frame,(x,y),(x+w,y+h),color,-1)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(105,139,151),1,cv2.LINE_AA)
            text(frame,name,x+18,y+h//2+7,(247,247,247),.73,2)
            if code==self.menu_hover:
                cv2.rectangle(frame,(x+8,y+h-9),
                    (x+8+int((w-16)*self.menu_progress),y+h-4),(140,250,180),-1)
        if self.menu_cursor is not None:
            cv2.circle(frame,self.menu_cursor,8,(255,255,255),-1,cv2.LINE_AA)
            cv2.ellipse(frame,self.menu_cursor,(17,17),0,0,
                        int(self.menu_progress*360),(130,250,180),3,cv2.LINE_AA)
        text(frame,"Menu ouvert : souris Windows suspendue",155,579,(170,190,205),.55)

    def mode_action(self):
        if self.mode == "MOUSE":
            if self.mouse_armed:
                self.disarm_mouse()
            else:
                self.mouse_armed = True
                self.action_btn.setText("Desactiver la souris")
                self.status.setText("Souris active. Echap ou coin ecran : arret.")
        elif self.mode == "KEYBOARD":
            self.typed = ""
            self.hover_key = None
            self.hover_fired = False
        elif self.mode == "CANVAS":
            self.canvas[:]=0
            self.ink[:]=0
            self.previous_draw=None
        elif self.mode == "3D":
            self.cube_reset()
        elif self.mode == "CALIBRATION":
            self.capture_corner()

    def capture_corner(self):
        if self.current_hand is None:
            self.status.setText("Montre ta main avant de capturer.")
            return
        point = np.clip(self.current_hand.cursor, 0, 1)
        if len(self.cal_corners) == 0:
            self.cal_corners = [point]
            self.action_btn.setText("Capturer le coin bas-droite")
        elif len(self.cal_corners) == 1:
            a = self.cal_corners[0]
            if point[0]-a[0] <= .1 or point[1]-a[1] <= .1:
                self.status.setText("Choisis un point plus bas et plus a droite.")
                return
            self.calibration = dict(x_min=float(a[0]),y_min=float(a[1]),
                                    x_max=float(point[0]),y_max=float(point[1]))
            (BASE/"calibration.json").write_text(json.dumps(self.calibration,indent=4),encoding="utf-8")
            self.cal_corners.append(point)
            self.action_btn.setText("Recommencer la calibration")
            self.status.setText("Calibration enregistree.")
        else:
            self.cal_corners = []
            self.action_btn.setText("Capturer le coin haut-gauche")

    def save_canvas(self):
        filename, _ = QFileDialog.getSaveFileName(self,"Sauvegarder le dessin",
                       str(BASE/"drawing.png"),"PNG (*.png)")
        if filename:
            if not filename.lower().endswith(".png"): filename += ".png"
            result = np.dstack((self.canvas,self.ink))
            if cv2.imwrite(filename,result):
                self.status.setText("Dessin enregistre.")
            else:
                QMessageBox.warning(self,"Erreur","Impossible de sauvegarder le dessin.")

    def canvas_point(self, nx, ny):
        ox,oy,vw,vh = self.viewport
        return (int(ox+nx*vw),int(oy+ny*vh))

    def calibrated(self, cursor):
        c=self.calibration
        return (float(np.clip((cursor[0]-c["x_min"])/(c["x_max"]-c["x_min"]),0,1)),
                float(np.clip((cursor[1]-c["y_min"])/(c["y_max"]-c["y_min"]),0,1)))

    def inside_calibration(self,cursor):
        c=self.calibration
        return (c["x_min"]-.025 <= cursor[0] <= c["x_max"]+.025 and
                c["y_min"]-.025 <= cursor[1] <= c["y_max"]+.025)

    def draw_calibration(self,frame):
        c=self.calibration
        cv2.rectangle(frame,self.canvas_point(c["x_min"],c["y_min"]),
                      self.canvas_point(c["x_max"],c["y_max"]),(110,230,130),2,cv2.LINE_AA)

    def release_mouse(self):
        if self.dragging:
            old = pyautogui.FAILSAFE
            try:
                pyautogui.FAILSAFE = False
                pyautogui.mouseUp()
            finally:
                pyautogui.FAILSAFE = old
        self.dragging = False
        self.mouse_state = None
        self.scroll_anchor = None

    def disarm_mouse(self):
        self.release_mouse()
        self.mouse_armed=False
        self.mouse_arm_started=None
        self.mouse_arm_ready=False
        if getattr(self,"mode",None)=="MOUSE" and hasattr(self,"action_btn"):
            self.action_btn.setText("Activer la souris")

    def render_mouse(self, frame, hand, now):
        self.draw_calibration(frame)
        if hand is None:
            self.release_mouse()
            self.mouse_arm_started=None
            self.mouse_arm_ready=False
            return "Souris active - main absente" if self.mouse_armed else "Souris inactive"
        cx,cy=self.calibrated(hand.cursor)
        cv2.circle(frame,self.canvas_point(*hand.cursor),9,(255,255,255),2)
        if not self.mouse_armed:
            if hand.left < .30:
                if self.mouse_arm_started is None:
                    self.mouse_arm_started=now
                held=now-self.mouse_arm_started
                if held>=1.1:
                    self.mouse_arm_ready=True
                    return "Relache le pincement pour activer la souris"
                return f"Activation souris: {held:.1f}/1.1 s"
            if hand.left > .45:
                if self.mouse_arm_ready:
                    self.mouse_armed=True
                    self.mouse_arm_started=None
                    self.mouse_arm_ready=False
                    self.action_btn.setText("Desactiver la souris")
                    return "Souris active"
                self.mouse_arm_started=None
            return "Maintiens pouce-index 1.1 s puis relache pour activer"
        sw,sh=self.screen_size
        try:
            if self.mouse_state=="LEFT":
                if hand.left>.45:
                    if self.dragging:
                        self.release_mouse()
                    else:
                        pyautogui.click()
                        self.mouse_state=None
                elif now-self.mouse_started>.4 and not self.dragging:
                    pyautogui.mouseDown()
                    self.dragging=True
            elif self.mouse_state=="RIGHT":
                if hand.right>.45: self.mouse_state=None
            elif hand.left<.30 and hand.left<=hand.right:
                self.mouse_state="LEFT"
                self.mouse_started=now
            elif hand.right<.30:
                pyautogui.rightClick()
                self.mouse_state="RIGHT"
            if hand.peace and hand.left>.45 and hand.right>.45 and self.mouse_state is None:
                if self.scroll_anchor is None: self.scroll_anchor=cy
                steps=int((self.scroll_anchor-cy)*28)
                if steps:
                    pyautogui.scroll(steps)
                    self.scroll_anchor-=steps/28
                return "SCROLL"
            self.scroll_anchor=None
            if self.mouse_state is None or self.dragging:
                pyautogui.moveTo(int(2+cx*(sw-5)),int(2+cy*(sh-5)))
            return "DRAG" if self.dragging else self.mouse_state or "MOVE"
        except pyautogui.FailSafeException:
            self.disarm_mouse()
            return "Arret de securite - souris desactivee"

    def keyboard_buttons(self):
        rows=[list("1234567890"),list("AZERTYUIOP"),list("QSDFGHJKLM"),
              list("WXCVBN")+[",",".","DEL"],["SPACE","CLEAR","COPY"]]
        result=[]
        for i,row in enumerate(rows):
            gap=5
            width=(W-40-gap*(len(row)-1))//len(row)
            for j,key in enumerate(row):
                result.append((key,20+j*(width+gap),365+i*53,width,50))
        return result

    def press_key(self,key):
        if key=="SPACE": self.typed+=" "
        elif key=="DEL": self.typed=self.typed[:-1]
        elif key=="CLEAR": self.typed=""
        elif key=="COPY": QApplication.clipboard().setText(self.typed)
        else: self.typed+=key

    def render_keyboard(self,frame,hand,now):
        self.draw_calibration(frame)
        buttons=self.keyboard_buttons()
        cursor=None
        selected=None
        if hand is not None and self.inside_calibration(hand.cursor):
            nx,ny=self.calibrated(hand.cursor)
            cursor=(int(20+nx*(W-41)),int(365+ny*261))
            for key,x,y,w,h in buttons:
                if x<=cursor[0]<x+w and y<=cursor[1]<y+h: selected=key; break
        if selected!=self.hover_key:
            self.hover_key=selected
            self.hover_since=now
            self.hover_fired=False
        progress=0
        if selected:
            delay=1.2 if selected=="CLEAR" else .8
            progress=min((now-self.hover_since)/delay,1)
            if progress>=1 and not self.hover_fired:
                self.press_key(selected)
                self.hover_fired=True
                self.last_key=selected
                self.last_key_time=now
        panel(frame,(12,50),(W-12,112))
        text(frame,self.typed[-54:] or "Pointe une lettre pour commencer",25,89,size=.72)
        panel(frame,(12,355),(W-12,H-12),alpha=.90)
        for key,x,y,w,h in buttons:
            color=(50,58,70)
            if key==selected: color=(145,110,35)
            if key==self.last_key and now-self.last_key_time<.45: color=(45,145,70)
            cv2.rectangle(frame,(x,y),(x+w,y+h),color,-1)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(90,105,120),1)
            tw,th=cv2.getTextSize(key,cv2.FONT_HERSHEY_SIMPLEX,.65,1)[0]
            text(frame,key,x+(w-tw)//2,y+(h+th)//2)
        if cursor:
            cv2.circle(frame,cursor,7,(255,255,255),-1,cv2.LINE_AA)
            cv2.ellipse(frame,cursor,(15,15),0,0,int(progress*360),(100,240,130),3,cv2.LINE_AA)
        return "Clavier - selection automatique" if selected is None else "Touche: "+selected

    def render_canvas(self,frame,hand):
        if hand is not None:
            x,y=self.canvas_point(*hand.cursor)
            if hand.fingers[0] and hand.fingers[1]:
                self.previous_draw=None
                if 52<=y<=104:
                    self.ink_color=clamp(int(x*len(PALETTE)/W),0,len(PALETTE)-1)
            elif hand.pointing and y>112 and 0<=x<W and 0<=y<H:
                point=(x,y)
                if self.previous_draw is None: self.previous_draw=point
                if self.ink_color==len(PALETTE)-1:
                    cv2.line(self.ink,self.previous_draw,point,0,42)
                else:
                    cv2.line(self.canvas,self.previous_draw,point,PALETTE[self.ink_color][1],6,cv2.LINE_AA)
                    cv2.line(self.ink,self.previous_draw,point,255,6,cv2.LINE_AA)
                self.previous_draw=point
            else: self.previous_draw=None
        else: self.previous_draw=None
        mask=self.ink>0
        frame[mask]=self.canvas[mask]
        for i,(name,color) in enumerate(PALETTE):
            x1=int(i*W/len(PALETTE)); x2=int((i+1)*W/len(PALETTE))-4
            cv2.rectangle(frame,(x1,52),(x2,104),color,-1)
            if i==self.ink_color: cv2.rectangle(frame,(x1,52),(x2,104),(255,255,255),3)
            text(frame,name,x1+12,85,(255,255,255),.65,2)
        return "Dessin - "+PALETTE[self.ink_color][0]

    def cube_reset(self):
        self.cube_center=np.array([W*.55,H*.55],dtype=float)
        self.rx=.4; self.ry=.6; self.cube_scale=1.
        self.cube_prev=None
        self.cube_mode="WAITING"

    def render_cube(self,frame,hand):
        mode="WAITING"
        if hand is not None:
            if self.cube_mode=="MOVE" and hand.left<.45: mode="MOVE"
            elif self.cube_mode=="ROTATE" and hand.right<.45: mode="ROTATE"
            elif hand.left<.30 and hand.left<=hand.right: mode="MOVE"
            elif hand.right<.30: mode="ROTATE"
            elif hand.peace and hand.left>.45 and hand.right>.45: mode="ZOOM"
            if self.cube_prev is not None and mode==self.cube_mode:
                dx,dy=hand.cursor-self.cube_prev
                if mode=="MOVE":
                    self.cube_center+=np.array([dx*W*1.5,dy*H*1.5])
                    self.cube_center[0]=np.clip(self.cube_center[0],90,W-90)
                    self.cube_center[1]=np.clip(self.cube_center[1],120,H-90)
                elif mode=="ROTATE": self.ry+=dx*6; self.rx+=dy*6
                elif mode=="ZOOM": self.cube_scale=np.clip(self.cube_scale*math.exp(-dy*2.5),.4,2.2)
            self.cube_prev=hand.cursor.copy()
        else: self.cube_prev=None
        self.cube_mode=mode
        cx,sx=math.cos(self.rx),math.sin(self.rx)
        cy,sy=math.cos(self.ry),math.sin(self.ry)
        rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
        ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
        verts=(VERTICES*self.cube_scale)@(ry@rx).T
        verts[:,2]+=6
        pts=np.array([(int(self.cube_center[0]+420*x/z),int(self.cube_center[1]-420*y/z))
                      for x,y,z in verts],dtype=np.int32)
        layer=frame.copy()
        for i in sorted(range(6),key=lambda n:np.mean(verts[FACES[n],2]),reverse=True):
            poly=pts[FACES[i]]
            cv2.fillConvexPoly(layer,poly,FACE_COLORS[i],cv2.LINE_AA)
            cv2.polylines(layer,[poly],True,(240,240,240),2,cv2.LINE_AA)
        cv2.addWeighted(layer,.86,frame,.14,0,frame)
        return f"3D - {mode} | Zoom: {self.cube_scale:.2f}"

    def draw_hand(self,frame,hand,label):
        points=[self.canvas_point(*p) for p in hand.raw]
        color=COLORS.get(hand.side,(245,245,245))
        for a,b in mp.solutions.hands.HAND_CONNECTIONS:
            cv2.line(frame,points[a],points[b],(15,18,22),4,cv2.LINE_AA)
            cv2.line(frame,points[a],points[b],color,2,cv2.LINE_AA)
        for p in points:
            cv2.circle(frame,p,4,(20,23,25),-1,cv2.LINE_AA)
            cv2.circle(frame,p,2,color,-1,cv2.LINE_AA)
        if label:
            xs,ys=zip(*points)
            x1=max(0,min(xs)-13); y1=max(0,min(ys)-13)
            x2=min(W-1,max(xs)+13); y2=min(H-1,max(ys)+13)
            if x2>=x1 and y2>=y1:
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,1,cv2.LINE_AA)
                tw,th=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.55,1)[0]
                lx=clamp(x1,0,max(0,W-tw-16)); ly=max(y1-5,65)
                panel(frame,(lx,ly-23),(lx+tw+16,ly+3),alpha=.93)
                text(frame,label,lx+8,ly-5,size=.55)

    def render_frame(self,native):
        now=time.monotonic()
        dt=max(now-self.last_frame_time,.001)
        self.fps=.9*self.fps+.1/dt
        self.last_frame_time=now
        native=cv2.flip(native,1)
        nh,nw=native.shape[:2]
        rgb=cv2.cvtColor(native,cv2.COLOR_BGR2RGB)
        results=self.hands.process(rgb)
        s=min(W/nw,H/nh); vw=int(nw*s); vh=int(nh*s)
        ox=(W-vw)//2; oy=(H-vh)//2
        self.viewport=(ox,oy,vw,vh)
        frame=np.full((H,W,3),(9,12,16),dtype=np.uint8)
        frame[oy:oy+vh,ox:ox+vw]=cv2.resize(native,(vw,vh))
        tracked=[]
        sides=set()
        if results.multi_hand_landmarks:
            for hand, handed in zip(results.multi_hand_landmarks,results.multi_handedness):
                side=handed.classification[0].label
                if side in sides: continue
                sides.add(side)
                if side not in self.filters:
                    self.filters[side]=(OneEuroFilter(),OneEuroFilter())
                tracked.append(HandState(hand.landmark,side,nw,nh,self.filters[side],now))
        for side in list(self.filters):
            if side not in sides:
                self.filters.pop(side)
                self.history[side].clear()
        hand=next((h for h in tracked if h.side==self.active_side),None)
        if hand is None:
            hand=next((h for h in tracked if h.side=="Right"),tracked[0] if tracked else None)
            if self.mode=="MOUSE": self.release_mouse()
            self.previous_draw=None; self.cube_prev=None
        self.active_side=hand.side if hand else None
        self.current_hand=hand
        status="Aucune main detectee" if not tracked else f"{len(tracked)} main(s) detectee(s)"
        menu_blocks=self.update_gesture_menu(tracked,hand,now)
        if menu_blocks:
            status="Menu gestuel - selection avec l'index" if self.menu_active else "Menu gestuel"
        elif self.mode=="MOUSE": status=self.render_mouse(frame,hand,now)
        elif self.mode=="CANVAS": status=self.render_canvas(frame,hand)
        elif self.mode=="3D": status=self.render_cube(frame,hand)
        elif self.mode=="CALIBRATION":
            self.draw_calibration(frame)
            for point in self.cal_corners:
                cv2.circle(frame,self.canvas_point(*point),8,(0,240,255),-1)
            if hand: cv2.circle(frame,self.canvas_point(*hand.cursor),10,(0,255,255),2)
            status="Clique sur Capturer le coin" if len(self.cal_corners)<2 else "Calibration enregistree"
        labels={}
        if self.mode=="AI" and tracked and not menu_blocks:
            features=[build_features(extract_features(h.lm,nw,nh,h.side)) for h in tracked]
            for h,prob in zip(tracked,self.model.predict_proba(np.asarray(features))):
                hist=self.history[h.side]; hist.append(prob)
                avg=np.mean(hist,axis=0); idx=int(np.argmax(avg)); score=float(avg[idx])
                gesture=self.model.classes_[idx] if score>=.75 and len(hist)>=3 else "UNKNOWN"
                labels[h.side]=f"{h.side} / {gesture} / {score*100:.0f}%"
        for h in tracked: self.draw_hand(frame,h,labels.get(h.side))
        if self.mode=="KEYBOARD" and not menu_blocks: status=self.render_keyboard(frame,hand,now)
        self.draw_gesture_menu(frame)
        panel(frame,(0,0),(W,44),alpha=.9)
        text(frame,MODES[self.mode][0],15,28,(160,240,110),.72,2)
        text(frame,f"{len(tracked)} HANDS | {self.fps:.0f} FPS LOOP",W-265,28,size=.57)
        return frame,status

    def tick(self):
        ok, frame=self.cap.read()
        if not ok:
            self.disarm_mouse()
            self.status.setText("Flux webcam indisponible.")
            return
        try:
            render,status=self.render_frame(frame)
            self.status.setText(status)
            rgb=cv2.cvtColor(render,cv2.COLOR_BGR2RGB)
            image=QImage(rgb.data,W,H,rgb.strides[0],QImage.Format.Format_RGB888).copy()
            pix=QPixmap.fromImage(image).scaled(self.video.size(),Qt.AspectRatioMode.KeepAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation)
            self.video.setPixmap(pix)
        except Exception as exc:
            self.disarm_mouse()
            self.timer.stop()
            self.status.setText(f"Erreur: {exc}")
            raise

    def closeEvent(self,event):
        self.timer.stop()
        self.disarm_mouse()
        if self.cap is not None: self.cap.release()
        self.hands.close()
        event.accept()


def main():
    app=QApplication(sys.argv)
    try:
        window=HandOS()
    except Exception as exc:
        QMessageBox.critical(None,"HandOS",str(exc))
        return 1
    window.show()
    return app.exec()


if __name__=="__main__":
    sys.exit(main())

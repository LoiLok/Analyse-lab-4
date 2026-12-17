"""Создание отчёта из results/summary.json."""
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, PageBreak, Spacer, Table, TableStyle

BASE = Path(__file__).resolve().parent
R = BASE / "results"
d = json.loads((R/"summary.json").read_text(encoding="utf8"))
for name, filename in [("TimesRU","times.ttf"),("TimesRU-Bold","timesbd.ttf")]:
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/"+filename))
pdfmetrics.registerFontFamily("TimesRU", normal="TimesRU", bold="TimesRU-Bold")
body = ParagraphStyle("body", fontName="TimesRU", fontSize=12, leading=16, spaceAfter=9)
head = ParagraphStyle("head", parent=body, fontName="TimesRU-Bold", fontSize=15, leading=19, spaceBefore=7)
title = ParagraphStyle("title", parent=head, fontSize=17, leading=21, alignment=TA_CENTER)
cap = ParagraphStyle("cap", parent=body, fontSize=10, leading=12, alignment=TA_CENTER)
def p(s, style=body):
    return Paragraph(s, style)
def pct(v):
    return f"{100*v:.2f}%".replace(".", ",")
def table(rows, widths):
    t = Table(rows, colWidths=[w*cm for w in widths], repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("FONTNAME",(0,0),(-1,-1),"TimesRU"),
        ("FONTSIZE",(0,0),(-1,-1),10),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e6eef7")),
        ("LINEBELOW",(0,0),(-1,0),.7,colors.HexColor("#205680")),
        ("LINEBELOW",(0,1),(-1,-1),.3,colors.lightgrey),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
    return t

story = [
    p("Лабораторная работа 4", title),
    p("Ансамблевая классификация", title),
    p("Основы интеллектуального анализа данных", cap),
    p("Формулировка задания", head),
    p("Разработать программу ансамблевой классификации. Провести эксперименты на Census Income, изменяя число участников ансамбля от 50 до 100 с шагом 10. Построить графики метрик и сравнить их с результатами одиночных деревьев из лабораторной работы 3."),
    p("Данные и исходные материалы", head),
    p('Использован набор <link href="https://archive.ics.uci.edu/dataset/2/adult" color="#205680">Adult (Census Income), UCI</link>. В объединённых данных 48 842 записи. Положительный класс соответствует годовому доходу выше 50 000 долларов. Код и данные находятся в <link href="./" color="#205680">каталоге работы</link>. <link href="ensemble.py" color="#205680">Программа</link>, <link href="experiments.py" color="#205680">эксперименты</link>, <link href="census_income.csv" color="#205680">данные</link>.'),
    p("Метод", head),
    p("Выбран случайный лес. Каждое дерево обучается на бутстреп-выборке. При выборе разбиения рассматривается случайное подмножество признаков. Итоговый класс определяется по средним вероятностям классов, полученным от деревьев."),
    p("Глубина деревьев ограничена 12, минимальный размер листа равен 10. Число признаков для рассмотрения в узле задаётся правилом sqrt. Категории кодируются бинарными индикаторами. Преобразование обучается на обучающей части."),
    p("Условия эксперимента", head),
    p("Данные разделены в отношении 80:20 со стратификацией и seed 42. Обучение содержит 39 073 записи, тестирование — 9 769. Использовано то же разбиение, что в работе 3. При увеличении числа деревьев ранее обученные деревья сохраняются."),
    PageBreak(),
    p("Графики качества", head),
    p("На графиках показаны accuracy, precision, recall и F1 для случайного леса. Горизонтальные линии обозначают результаты одиночных деревьев из работы 3 при доле обучения 80%."),
    Image(str(R/"metrics.png"), width=16*cm, height=16*cm*7.5/11),
    p("Рисунок 1. Метрики на тестовой выборке в зависимости от числа деревьев.", cap),
    p("Линии Information gain и Gini index совпадают для всех четырёх метрик. Шкалы по вертикали подобраны по диапазону значений каждой метрики."),
    PageBreak(),
    p("Численные результаты", head),
    p("Случайный лес", head),
]
keys = ["accuracy","precision","recall","f1"]
story.append(table([["Деревьев","Accuracy","Precision","Recall","F1"]] +
    [[str(r["members"])] + [pct(r[k]) for k in keys] for r in d["forest"]], [3,3.2,3.2,3.2,3.2]))
story += [Spacer(1,8),p("Одиночные деревья", head)]
story.append(table([["Критерий","Accuracy","Precision","Recall","F1"]] +
    [[r["criterion"]] + [pct(r[k]) for k in keys] for r in d["baseline"]], [4.3,2.9,3.1,2.8,2.7]))
forest = d["forest"][-1]
base = next(r for r in d["baseline"] if r["criterion"]=="gini")
delta = lambda k: f"{100*(forest[k]-base[k]):.2f}".replace(".", ",")
story += [p("Анализ и вывод", head),
    p("При 100 деревьях accuracy составляет "+pct(forest["accuracy"])+", F1 — "+pct(forest["f1"])+
      ". По сравнению с одиночным деревом Gini accuracy выше на "+delta("accuracy")+
      " п. п., F1 — на "+delta("f1")+" п. п. Precision и recall также выше."),
    p("При 50–100 деревьях F1 меняется мало. На этом разбиении максимальный F1 получен при 50 деревьях. Gain ratio у одиночного дерева даёт более высокую precision, но заметно меньшую recall. Сравнение отражает одно разбиение и выбранные параметры моделей.")]
def footer(c, doc):
    c.setFont("TimesRU",10)
    c.drawCentredString(A4[0]/2, 1.1*cm, str(doc.page))
doc = SimpleDocTemplate(str(BASE/"Отчёт 4.pdf"), pagesize=A4, leftMargin=2.2*cm,
    rightMargin=2.2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
    title="Лабораторная работа 4. Ансамблевая классификация")
doc.build(story,onFirstPage=footer,onLaterPages=footer)

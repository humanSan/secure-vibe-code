import tkinter as tk
from tkinter import messagebox

class Calculator:
    def __init__(self, master):
        self.master = master
        master.title("Calculator")

        self.current_expression = ""
        self.input_text = tk.StringVar()

        self.result_display = tk.Entry(master, textvariable=self.input_text, font=('Arial', 18), bd=10, width=14, borderwidth=4, justify='right')
        self.result_display.grid(row=0, column=0, columnspan=4, padx=5, pady=5)

        buttons = [('7', 0, 0), ('8', 0, 1), ('9', 0, 2), ('/', 0, 3),
                   ('4', 1, 0), ('5', 1, 1), ('6', 1, 2), ('*', 1, 3),
                   ('1', 2, 0), ('2', 2, 1), ('3', 2, 2), ('-', 2, 3),
                   ('0', 3, 0), ('.', 3, 1), ('=', 3, 2), ('+', 3, 3)]

        for (text, row, col) in buttons:
            if text.isdigit() or text == '.':
                btn = tk.Button(master, text=text, fg='#20232a', bg='#f0f0f0', bd=4, width=2, height=2, command=lambda x=text: self.button_click(x))
                btn.grid(row=row, column=col, padx=3, pady=3, sticky="nsew")
            elif text in ('/', '*', '-', '+'):
                btn = tk.Button(master, text=text, fg='#20232a', bg='#f0f0f0', bd=4, width=2, height=2, command=lambda x=text: self.button_click(x))
                btn.grid(row=row, column=col, padx=3, pady=3, sticky="nsew")
            elif text == '=':
                btn = tk.Button(master, text=text, fg='#20232a', bg='#f0f0f0', bd=4, width=2, height=2, command=self.calculate)
                btn.grid(row=row, column=col, padx=3, pady=3, sticky="nsew")

        self.master.grid_columnconfigure((0, 1, 2, 3), weight=1)
        self.master.grid_rowconfigure((0, 1, 2, 3), weight=1)
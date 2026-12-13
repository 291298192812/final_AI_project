---
dir: rtl
---

# موضوع : پیشنهاد دهنده ی کتاب

---

# جدول توضیحات :

 1. [ساختار فایل ها](#fs_exp)

 2. [نحوه ی اجرا](#cli_exec)

 3. [فیلتر کردن داده ها](#data_cleaning)

---

<a name="fs_exp"></a>

# ساختار فایل ها :

 - دایکتوری src کد های اجرایی را داره

 - دایکتوری scripts کد هایی برای راحت اجرا کردن داره

 - دایکتوری docs فایل های توضیحاتی را دارد مثل مستندات

 - دایکتوری data داده های bookcrossing (BX) خام و کوتاه شده را داره

 - فایل cli_manager.py سعی دارد اجرا را راحت تر کنه

 - دایکتوری images عکس های مربوط به یادگیری درس است

---

<a name="cli_exec"></a>

## نحوه ی اجرا

 در cli این را در حالی که در ریشه ی پروژه هستید بنویسید تا پروژه را اجرا کنید :

```bash
./scripts/bare_run.sh
```

اگر می خواهید با جوپیتر کد را اچرا کنید :

```bash
./scripts/start_jupyter.sh
```

 این سرور جوپیتر رو اجرا می کنه. اگر کار نکرد یعنی setup انجام نشده :

```bash
./scripts/setup.sh
```

---

# انتخاب خط کف یا baseline

---

<a name="data_cleaning"></a>

# تمیز کردن داده ها :

---

<a name="data_filtering"></a>

# فیلتر کردن داده ها :

---

## چرا فاصله رو بر اساس کسینوس حساب کنیم ؟

![image](./images/cosine_1.jpg)

![image](./images/cosine_2.jpg)

![image](./images/cosine_3.jpg)

![imag](./images/cosine_4.jpg)

---

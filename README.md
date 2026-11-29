# Karena Player Intelligence System — CPE342

โปรเจกต์ Machine Learning สำหรับทีม 5 คน ประกอบด้วย 5 งาน และรวมผลเป็น CSV สำหรับส่ง Kaggle

## โครงสร้างโปรเจกต์

```text
reference/             เอกสารอ้างอิงและข้อกำหนด
data/raw/              ข้อมูลต้นฉบับ แยก Task1–Task5
data/processed/        โฟลเดอร์เสริมสำหรับข้อมูลที่เตรียมแล้ว ปัจจุบันไม่มี สร้างเมื่อจำเป็น
Task1/                 Anti-Cheat Pre-Filter
Task2/                 Player Segment Classification
Task3/                 Player Monthly Spending Prediction
Task4/                 Game Title Detection
Task5/                 Account Security Monitoring
scripts/               สคริปต์ส่วนกลางสำหรับรวมและตรวจ submission
models/                โมเดลที่ฝึกแล้ว แยก Task1–Task5
submissions/           ผลทำนายและ CSV สำหรับส่ง Kaggle
reports/figures/       ภาพและกราฟสำหรับรายงาน
reports/experiments/   บันทึกการทดลอง
```

## เริ่มต้นใช้งาน

อ่าน [คู่มือโปรเจกต์](reference/CPE342_PROJECT_GUIDE.md) และตรวจสอบกติกาทางการก่อนพัฒนา
โค้ดและ notebook ของทั้ง 5 Task อยู่ในโฟลเดอร์ `Task1/`–`Task5/` แล้ว
ข้อมูลดิบและ CSV ผลทำนายไม่ได้ส่งขึ้น Git สมาชิกต้องจัดวางข้อมูลตาม `data/README.md`
ก่อนรันแต่ละงาน

อ่าน [คู่มือโครงสร้างและการแบ่ง branch สำหรับทีม](TEAM_GUIDE.md) ก่อนเริ่มงาน

สร้าง Python environment จากโฟลเดอร์หลัก (ตัวอย่างสำหรับ Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Task3/requirements.txt
```

เปลี่ยน `Task3` เป็นงานที่ต้องการเพื่อติดตั้ง dependencies ตาม
`TaskN/requirements.txt` ไฟล์ `requirements.txt` ที่ root เป็นเพียง scaffold

## การทำซ้ำผล Task 2 และ Task 3

| งาน | ขั้นตอน | หลักฐานและข้อจำกัด |
|---|---|---|
| Task 2 | ติดตั้ง `Task2/requirements.txt` แล้ว Restart → Run All ใน `Task2/notebooks/task-2-player-segment-classification.ipynb` | Notebook ฝึก LR/XGBoost ใหม่และโหลด TabM จาก `Task2/checkpoints/` ที่ตรวจ SHA256 ก่อนใช้; โค้ดฝึก TabM อยู่ใน `Task2/tabm_training/` และต้องใช้ GPU กับข้อมูลดิบตาม protocol |
| Task 3 | ติดตั้ง `Task3/requirements.txt` แล้ว Restart → Run All ใน `Task3/notebooks/task-3-monthly-spending-prediction.ipynb` | Notebook ฝึก tree ensemble และ scratch MLP 75/25 แล้วสร้าง `submissions/task3.csv`; `reports/experiments/task3_run_metadata.json` บันทึกเฉพาะ tree ensemble ส่วนผล blend อยู่ใน notebook และ `models/Task3/run_manifest.json` ที่สร้างเมื่อรัน |

ผล audit/holdout เป็นคะแนนประเมินภายใน ไม่ใช่คะแนน Kaggle ราย Task
อ่านวิธีแบ่งข้อมูล ค่า metric และข้อจำกัดใน README ของแต่ละ Task ก่อนเทียบตัวเลข

## การทำงานร่วมกัน

1. ผู้ดูแลนำโครงสร้างกลางเข้า `main` ก่อนเริ่มแบ่งงาน
2. สมาชิกอัปเดต `main` แล้วสร้าง branch ตามงาน เช่น `task1/anti-cheat`
3. พัฒนาในโฟลเดอร์ Task ของตนเอง และบันทึกวิธีรันกับผลการทดลอง
4. เปิด Pull Request เข้า `main` และให้เพื่อนตรวจสอบก่อน merge
5. ประสานผู้ดูแลไฟล์กลางเมื่อแก้ requirements หรือสคริปต์รวม submission

ตัวอย่างเริ่มงานหลังโครงสร้างกลางอยู่บน remote แล้ว:

```powershell
git switch main
git pull origin main
git switch -c task1/anti-cheat
```

## ข้อตกลงข้อมูลและผลทำนาย

- เก็บข้อมูลต้นฉบับใน `data/raw/TaskN/` โดยไม่แก้ไขต้นฉบับ
- Fit preprocessing ด้วยข้อมูลฝึกที่กติกาอนุญาตเท่านั้น
- เก็บโมเดลใน `models/TaskN/` และผลทำนายใน `submissions/`
- แต่ละ Task ส่งออก CSV ที่มี `id` และ `taskN` เช่น `id,task1` พร้อมหนึ่งผลทำนายต่อ ID
- รวมผลด้วย ID ตาม `sample_submission.csv` ทางการ พร้อมรักษาลำดับและชื่อคอลัมน์
- ยืนยันการจับคู่ ID ของแต่ละชุดข้อมูลก่อนสร้างผลทำนาย ห้ามสมมติว่าลำดับแถวตรงกัน
- ไม่ commit ข้อมูลดิบ ผลทำนาย หรือ secrets ซึ่งถูกยกเว้นไว้ใน `.gitignore`; checkpoint TabM ของ Task 2 เป็นข้อยกเว้นที่เก็บไว้ใน `Task2/checkpoints/` เพื่อทำซ้ำ inference
- ใช้ pretrained models ได้เฉพาะ Task 4 และไม่ใช้ AutoML
- Task 5 ต้องยืนยันวิธี fit ข้อมูลกับกติกาทางการก่อน เพราะคู่มือระบุทั้ง test-only และข้อห้ามฝึกบน test

## ข้อจำกัดของชุดส่ง

ผลทำนาย Task 1–3 และ Task 5 สร้างตาม notebook ของแต่ละงาน ส่วน Task 4
ต้องดาวน์โหลด artifacts ตาม `Task4/ARTIFACTS.md` ก่อนรัน inference
ไฟล์รวมใน `submissions/` ไม่อยู่ใน Git จึงต้องตรวจรุ่นของไฟล์และการจับคู่ ID
กับ `data/raw/sample_submission.csv` ทุกครั้งก่อนใช้เป็นหลักฐานประกอบคะแนน

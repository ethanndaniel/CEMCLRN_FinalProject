# **CEMCLRN FINAL PROJECT**
CSE: Machine Learning (CEMCLRN), 1st Term AY 2026-2027 Group 2, Section S03

Members:
1. Daniel Jedrick C. Dabuit
2. Ethan Daniel B. Magbatoc
3. Jose Bryan L. Perez
4. Tara Ysabel P. Uy


**PROBLEM STATEMENT**

Proper hydration is an essential need especially to students who study and work for hours on end. This project aims to create a tracker system that helps students drink the recommended water amount for the day. This system revolves around a laptop and webcam (Tier 1) for motion detection, that detects drinking actions and bottle presence locally. These event logs are sent to the cloud (Tier 2) which then learns the user’s drinking patterns and predicts when they’re likely to forget to drink, sending reminders to meet the recommended water consumption.


**PROJECT SETUP**
1. pull repo: https://github.com/ethanndaniel/CEMCLRN_FinalProject.git
2. open terminal and type: python Tier1/main.py to run

3. WIP: run uvicorn main:app --reload in tier2/main.py
4. access http://127.0.0.1:8000 for FastAPI testing

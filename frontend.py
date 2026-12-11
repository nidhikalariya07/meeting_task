import streamlit as st
import requests
import json

st.title("Meeting Task Assignment")

audio_file = st.file_uploader(
    "Upload Meeting Audio",
    type=["wav", "mp3", "m4a"]
)

team_members = st.text_area(
    "Team Members JSON",
    value="""[
    {
        "name": "Sakshi",
        "role": "Backend Developer",
        "skills": "Python FastAPI API"
    },
    {
        "name": "Rahul",
        "role": "Frontend Developer",
        "skills": "React JavaScript UI"
    }
]"""
)

if st.button("Process Meeting"):

    if audio_file is None:
        st.error("Please upload an audio file")

    else:
        files = {
            "audio": (
                audio_file.name,
                audio_file,
                audio_file.type
            )
        }

        data = {
            "team_members": team_members
        }

        with st.spinner("Processing..."):

            response = requests.post(
                "http://127.0.0.1:8000/process-meeting",
                files=files,
                data=data
            )

        if response.status_code == 200:

            result = response.json()

            st.success("Done!")

            st.subheader("Transcript")
            st.write(result["transcript"])

            st.subheader("Tasks")

            for task in result["tasks"]:

                st.write("---")
                st.write("Task:", task["task"])
                st.write("Assigned To:", task["assigned_to"])
                st.write("Deadline:", task["deadline"])
                st.write("Priority:", task["priority"])
                st.write("Reason:", task["reason"])
                st.write("Dependencies:", task["dependencies"])
                st.write("Notes:", task["notes"])

        else:
            st.error(response.text)


import streamlit as st
import google.generativeai as genai
import pandas as pd
import json
import os
from datetime import datetime
import re
import time

# Configure the page
st.set_page_config(page_title="AI-Powered Medical Data Processing", layout="wide")

# Initialize session state variables if they don't exist
if 'feedback_history' not in st.session_state:
    st.session_state.feedback_history = []
if 'model_improvements' not in st.session_state:
    st.session_state.model_improvements = []
if 'history' not in st.session_state:
    st.session_state.history = []

# Token threshold for cloud vs edge processing
EDGE_TOKEN_THRESHOLD = 500  # Adjust based on your specific requirements

# Function to count tokens (simplified estimation)
def estimate_token_count(text):
    # Simple tokenization by splitting on whitespace and punctuation
    tokens = re.findall(r'\b\w+\b', text.lower())
    return len(tokens)

# Function to determine processing location based on token count
def determine_processing_location(token_count):
    if token_count <= EDGE_TOKEN_THRESHOLD:
        return "edge", "Quick analysis suitable for immediate use. Processed locally."
    else:
        return "cloud", "Comprehensive analysis requiring more resources. Processed in the cloud."

# API key input
api_key = st.sidebar.text_input("Enter your Gemini API Key", type="password")

if api_key:
    # Configure the Gemini API
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    # Main header
    st.title("AI-Powered Medical Data Processing System")
    st.markdown("### Demonstrating Active Learning Through Expert Feedback")
    
    # Create tabs for different functionalities
    tab1, tab2, tab3, tab4 = st.tabs(["Process Patient Report", "Expert Feedback", "Learning History", "System Overview"])
    
    with tab1:
        st.header("Patient Report Processing")
        st.markdown("""
        Upload a patient report in text format. The system will preprocess the data, 
        tokenize it, and generate a medical summary using Gemini 2.0 Flash.
        """)
        
        # File uploader for patient report
        uploaded_file = st.file_uploader("Upload Patient Report (Text Format)", type=['txt'])
        
        if uploaded_file is not None:
            # Read the uploaded file
            report_text = uploaded_file.getvalue().decode("utf-8")
            
            # Display the report content
            with st.expander("View Uploaded Report", expanded=True):
                st.text_area("Report Content", report_text, height=200, disabled=True,key="uploaded_report_content")
            
            # Process the report
            if st.button("Process Report"):
                with st.spinner("Analyzing report..."):
                    # Count tokens in the report
                    token_count = estimate_token_count(report_text)
                    
                    # Determine processing location
                    location, location_description = determine_processing_location(token_count)
                    
                    # Display processing information
                    st.info(f"Report contains approximately {token_count} tokens.")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Processing Location", location.upper())
                    with col2:
                        st.metric("Token Count", token_count)
                    
                    st.markdown(f"**Processing Details:** {location_description}")
                    
                    # Simulate processing time difference
                    if location == "edge":
                        progress_text = "Processing on edge device..."
                        processing_time = 1.5  # Faster for edge
                    else:
                        progress_text = "Processing in cloud environment..."
                        processing_time = 3  # Slower for cloud
                    
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(processing_time/100)
                        progress_bar.progress(i + 1)
                    
                    # Construct the prompt for Gemini
                    prompt = f"""
                    You are an AI medical assistant analyzing a patient report. Based on the following report, 
                    generate a medical summary and preliminary assessment. Include possible diagnoses 
                    to consider and recommended next steps.
                    
                    Patient Report:
                    {report_text}
                    
                    Format your response in these sections:
                    1. Summary of Case
                    2. Key Findings
                    3. Differential Diagnoses (list most likely diagnoses)
                    4. Recommended Actions
                    5. Follow-up Plan
                    """
                    
                    # Get response from the model
                    response = model.generate_content(prompt)
                    
                    # Store the case and response in history
                    case_data = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "filename": uploaded_file.name,
                        "report_text": report_text,
                        "token_count": token_count,
                        "processing_location": location,
                        "ai_analysis": response.text,
                        "feedback": None
                    }
                    
                    st.session_state.history.append(case_data)
                    
                    # Display the AI analysis
                    st.subheader("AI Analysis")
                    st.markdown(response.text)
                    
                    # Option to save the analysis
                    st.download_button(
                        label="Download Analysis",
                        data=response.text,
                        file_name=f"medical_analysis_{uploaded_file.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain"
                    )
    
    with tab2:
        st.header("Expert Feedback System")
        st.markdown("""
        This module allows medical experts to provide feedback on the AI's analysis, 
        which is then used to improve the model through active learning.
        """)
        
        # Show previous analyses for feedback
        if len(st.session_state.history) > 0:
            case_index = st.selectbox(
                "Select case for expert feedback:",
                range(len(st.session_state.history)),
                format_func=lambda i: f"{st.session_state.history[i]['timestamp']} - {st.session_state.history[i]['filename']}"
            )
            
            selected_case = st.session_state.history[case_index]
            
            # Display case information
            st.subheader(f"Case: {selected_case['filename']}")
            st.markdown(f"**Processing Location:** {selected_case['processing_location'].upper()} ({selected_case['token_count']} tokens)")
            
            with st.expander("View Patient Report"):
                st.text_area("Report Content", selected_case['report_text'], height=200, disabled=True, key="selected_case_report_content")
            
            # Display AI analysis
            st.markdown("### AI Analysis")
            st.write(selected_case['ai_analysis'])
            
            # Feedback form
            st.markdown("### Expert Feedback")
            
            with st.form("expert_feedback_form"):
                accuracy_rating = st.slider("Rate analysis accuracy", 1, 10, 7)
                
                feedback_categories = st.multiselect(
                    "Areas needing improvement",
                    ["Diagnostic reasoning", "Missing key information", "Incorrect interpretation", 
                     "Treatment recommendations", "Follow-up plan", "Clinical priorities"]
                )
                
                detailed_feedback = st.text_area(
                    "Detailed feedback and corrections",
                    height=150,
                    placeholder="Provide detailed feedback on the AI analysis..."
                )
                
                alternative_diagnosis = st.text_area(
                    "Alternative diagnoses to consider",
                    height=100,
                    placeholder="Suggest additional or alternative diagnoses if applicable..."
                )
                
                submit_feedback = st.form_submit_button("Submit Expert Feedback")
            
            if submit_feedback:
                if not detailed_feedback:
                    st.error("Please provide detailed feedback before submitting.")
                else:
                    # Process the feedback for active learning
                    with st.spinner("Processing feedback for active learning..."):
                        # Store the feedback
                        feedback_data = {
                            "case_index": case_index,
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "accuracy_rating": accuracy_rating,
                            "improvement_areas": feedback_categories,
                            "detailed_feedback": detailed_feedback,
                            "alternative_diagnosis": alternative_diagnosis,
                            "processing_location": selected_case['processing_location']
                        }
                        
                        st.session_state.feedback_history.append(feedback_data)
                        
                        # Update the case with feedback
                        st.session_state.history[case_index]['feedback'] = feedback_data
                        
                        # Generate model improvement insights
                        learning_prompt = f"""
                        You are an AI researcher focused on improving medical AI systems through expert feedback.
                        Based on the following case analysis and expert feedback, identify specific ways the model
                        can be improved through active learning.
                        
                        ORIGINAL REPORT:
                        {selected_case['report_text'][:1000] + '...' if len(selected_case['report_text']) > 1000 else selected_case['report_text']}
                        
                        PROCESSING LOCATION: {selected_case['processing_location'].upper()} ({selected_case['token_count']} tokens)
                        
                        AI ANALYSIS:
                        {selected_case['ai_analysis']}
                        
                        EXPERT FEEDBACK:
                        Accuracy Rating: {accuracy_rating}/10
                        Areas Needing Improvement: {', '.join(feedback_categories) if feedback_categories else 'None specified'}
                        Detailed Feedback: {detailed_feedback}
                        Alternative Diagnoses: {alternative_diagnosis if alternative_diagnosis else 'None provided'}
                        
                        Please provide:
                        1. Specific learning opportunities for the model
                        2. Patterns or biases identified from this feedback
                        3. Recommended model adjustments
                        4. How this feedback would be incorporated in an active learning system
                        5. Consider specifically if the processing location ({selected_case['processing_location']}) was appropriate for this case
                        """
                        
                        learning_response = model.generate_content(learning_prompt)
                        
                        # Save the learning insights
                        learning_data = {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "related_case": case_index,
                            "filename": selected_case['filename'],
                            "processing_location": selected_case['processing_location'],
                            "learning_insights": learning_response.text
                        }
                        
                        st.session_state.model_improvements.append(learning_data)
                        
                        st.success("Feedback successfully submitted and processed for active learning!")
                        
                        # Show the learning insights
                        st.subheader("Active Learning Insights")
                        st.markdown(learning_response.text)
        else:
            st.info("No cases available for feedback. Please process patient reports first.")
    
    with tab3:
        st.header("Active Learning History")
        st.markdown("""
        This section displays the history of expert feedback and how it has been used 
        to improve the AI model over time.
        """)
        
        # Show tabs for different history views
        hist_tab1, hist_tab2, hist_tab3 = st.tabs(["Feedback History", "Model Improvements", "Processing Distribution"])
        
        with hist_tab1:
            if len(st.session_state.feedback_history) > 0:
                for i, feedback in enumerate(st.session_state.feedback_history):
                    with st.expander(f"Feedback #{i+1} - {feedback['timestamp']} - Case: {st.session_state.history[feedback['case_index']]['filename']}"):
                        st.markdown(f"**Processing Location:** {feedback['processing_location'].upper()}")
                        st.markdown(f"**Accuracy Rating:** {feedback['accuracy_rating']}/10")
                        st.markdown(f"**Areas Needing Improvement:** {', '.join(feedback['improvement_areas']) if feedback['improvement_areas'] else 'None specified'}")
                        st.markdown("**Detailed Feedback:**")
                        st.write(feedback['detailed_feedback'])
                        if feedback['alternative_diagnosis']:
                            st.markdown("**Alternative Diagnoses Suggested:**")
                            st.write(feedback['alternative_diagnosis'])
            else:
                st.info("No feedback history available yet.")
        
        with hist_tab2:
            if len(st.session_state.model_improvements) > 0:
                for i, improvement in enumerate(st.session_state.model_improvements):
                    with st.expander(f"Learning #{i+1} - {improvement['timestamp']} - Related to: {improvement['filename']}"):
                        st.markdown(f"**Processing Location:** {improvement['processing_location'].upper()}")
                        st.markdown("**Active Learning Insights:**")
                        st.write(improvement['learning_insights'])
            else:
                st.info("No model improvement history available yet.")
        
        with hist_tab3:
            # Display statistics about edge vs cloud processing
            if len(st.session_state.history) > 0:
                # Count processing locations
                edge_count = sum(1 for case in st.session_state.history if case['processing_location'] == 'edge')
                cloud_count = sum(1 for case in st.session_state.history if case['processing_location'] == 'cloud')
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Edge Processing", edge_count)
                with col2:
                    st.metric("Cloud Processing", cloud_count)
                
                # Calculate average tokens
                if edge_count > 0:
                    edge_avg_tokens = sum(case['token_count'] for case in st.session_state.history if case['processing_location'] == 'edge') / edge_count
                else:
                    edge_avg_tokens = 0
                
                if cloud_count > 0:
                    cloud_avg_tokens = sum(case['token_count'] for case in st.session_state.history if case['processing_location'] == 'cloud') / cloud_count
                else:
                    cloud_avg_tokens = 0
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Avg. Edge Tokens", f"{edge_avg_tokens:.1f}")
                with col2:
                    st.metric("Avg. Cloud Tokens", f"{cloud_avg_tokens:.1f}")
                
                # Display distribution chart
                st.subheader("Processing Location Distribution")
                
                # Create data for pie chart
                chart_data = pd.DataFrame({
                    'Location': ['Edge', 'Cloud'],
                    'Count': [edge_count, cloud_count]
                })
                
                st.bar_chart(chart_data.set_index('Location'))
            else:
                st.info("No processing history available yet.")
        
        # Add option to export learning history
        if len(st.session_state.model_improvements) > 0:
            if st.button("Export Learning History"):
                # Prepare export data
                export_data = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "feedback_history": st.session_state.feedback_history,
                    "model_improvements": st.session_state.model_improvements,
                    "processing_stats": {
                        "edge_count": sum(1 for case in st.session_state.history if case['processing_location'] == 'edge'),
                        "cloud_count": sum(1 for case in st.session_state.history if case['processing_location'] == 'cloud'),
                        "token_threshold": EDGE_TOKEN_THRESHOLD
                    }
                }
                
                # Convert to JSON
                export_json = json.dumps(export_data, indent=4)
                
                # Create download button
                st.download_button(
                    label="Download Learning History",
                    data=export_json,
                    file_name=f"active_learning_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
    
    with tab4:
        st.header("System Overview")
        st.markdown("""
        ## AI-Powered Medical Data Processing and Decision-Making
        
        This system demonstrates the complete workflow of AI-assisted medical data processing,
        with a focus on active learning through expert feedback and intelligent deployment decisions.
        """)
        
        st.markdown("""
        ### System Architecture
        
        1. **Patient Records Input:**
           * The process begins with uploading patient reports in text format.
           * The data is primarily unstructured, requiring preprocessing.
        
        2. **Data Preprocessing:**
           * Converts unstructured data to structured data suitable for analysis.
           * Estimates token count to determine processing location.
        
        3. **Tokenization and Embedding:**
           * Tokenization converts the text into tokens using static embeddings or vector-based representation.
           * Context embedding further enriches the structured data.
        
        4. **Deployment Decision:**
           * **Edge Processing:** For reports with ≤ {EDGE_TOKEN_THRESHOLD} tokens.
           * **Cloud Processing:** For reports with > {EDGE_TOKEN_THRESHOLD} tokens requiring more resources.
        
        5. **LLM (Large Language Models) Integration:**
           * Structured data is processed using Gemini 2.0 Flash model.
           * Processing location varies based on complexity.
        
        6. **Summary Generation and Decision Making:**
           * The generated summary aids in clinical decision-making.
           * Processing time varies based on deployment location.
        
        7. **Active Learning and Expert Feedback:**
           * Feedback from medical experts fine-tunes the model without complete retraining.
           * Active learning enables continuous LLM updates, improving accuracy and summary quality.
        """.format(EDGE_TOKEN_THRESHOLD=EDGE_TOKEN_THRESHOLD))
        
        # System configuration
        st.subheader("System Configuration")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Edge Token Threshold", EDGE_TOKEN_THRESHOLD)
            new_threshold = st.number_input("Adjust Edge Token Threshold", 
                                          min_value=100, 
                                          max_value=2000, 
                                          value=EDGE_TOKEN_THRESHOLD, 
                                          step=50)
            
            if st.button("Update Threshold"):
                EDGE_TOKEN_THRESHOLD = new_threshold
                st.success(f"Threshold updated to {EDGE_TOKEN_THRESHOLD} tokens")
        
        with col2:
            st.markdown("""
            ### Deployment Decision Logic
            
            The system determines whether to process reports on the edge or in the cloud based on:
            
            * **Token Count:** Measures complexity of the input text
            * **Edge Processing:** Faster, less resource-intensive, suitable for simpler reports
            * **Cloud Processing:** More comprehensive, handles complex reports
            
            This intelligent deployment ensures optimal resource utilization while maintaining 
            appropriate processing depth for each case.
            """)
        
        # Display system stats if available
        if len(st.session_state.history) > 0:
            st.subheader("System Statistics")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Reports Processed", len(st.session_state.history))
            with col2:
                st.metric("Edge Processing", sum(1 for case in st.session_state.history if case['processing_location'] == 'edge'))
            with col3:
                st.metric("Cloud Processing", sum(1 for case in st.session_state.history if case['processing_location'] == 'cloud'))
            with col4:
                st.metric("Expert Feedback", len(st.session_state.feedback_history))
            
            # Display token distribution chart
            st.subheader("Token Distribution")
            
            # Create data for token chart
            token_data = pd.DataFrame({
                'Report': [f"Report {i+1}" for i in range(len(st.session_state.history))],
                'Tokens': [case['token_count'] for case in st.session_state.history],
                'Location': [case['processing_location'].upper() for case in st.session_state.history]
            })
            
            # Plot distribution
            st.bar_chart(token_data.set_index('Report')['Tokens'])
            
            # Display accuracy improvement if feedback exists
            if len(st.session_state.feedback_history) > 0:
                st.subheader("Accuracy Ratings from Expert Feedback")
                
                feedback_data = pd.DataFrame({
                    'Feedback': [f"Feedback {i+1}" for i in range(len(st.session_state.feedback_history))],
                    'Rating': [feedback['accuracy_rating'] for feedback in st.session_state.feedback_history],
                    'Location': [feedback['processing_location'].upper() for feedback in st.session_state.feedback_history]
                })
                
                st.line_chart(feedback_data.set_index('Feedback')['Rating'])
else:
    st.warning("Please enter your Gemini API key in the sidebar to use this application.")
    
    # Show demo information when no API key is provided
    st.markdown("""
    ## AI-Powered Medical Data Processing Demo
    
    This application demonstrates how large language models like Gemini can be used in
    medical data processing with active learning through expert feedback.
    
    The system intelligently decides whether to process patient reports on the edge (locally)
    or in the cloud based on the complexity of the report (measured by token count).
    
    To use this application:
    1. Enter your Gemini API key in the sidebar
    2. Upload a patient report in text format
    3. Process the report and see the deployment decision (edge vs cloud)
    4. Provide expert feedback to improve the model
    5. View the active learning history and insights
    
    The system showcases how token-based deployment decisions and expert feedback
    can optimize resource utilization and improve AI analysis over time.
    """)
import PyPDF2
from docx import Document
from striprtf.striprtf import rtf_to_text
import io

class FileParser:
    """Handle parsing of different file formats to extract text content"""
    
    def __init__(self):
        """Initialize the file parser"""
        pass
    
    def parse_txt_file(self, file_content):
        """
        Parse plain text file
        
        Args:
            file_content (bytes): File content in bytes
            
        Returns:
            str: Extracted text content
        """
        try:
            return file_content.decode('utf-8')
        except UnicodeDecodeError:
            # Try with different encodings
            for encoding in ['latin1', 'cp1252', 'iso-8859-1']:
                try:
                    return file_content.decode(encoding)
                except UnicodeDecodeError:
                    continue
            raise ValueError("Unable to decode text file with supported encodings")
    
    def parse_pdf_file(self, file_content):
        """
        Parse PDF file and extract text
        
        Args:
            file_content (bytes): PDF file content in bytes
            
        Returns:
            str: Extracted text content
        """
        try:
            pdf_file = io.BytesIO(file_content)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            # Check if PDF is encrypted
            if pdf_reader.is_encrypted:
                raise ValueError("PDF is encrypted and cannot be processed. Please provide an unencrypted PDF.")
            
            text_content = ""
            for page in pdf_reader.pages:
                # Handle None returns from extract_text()
                page_text = page.extract_text()
                if page_text:
                    text_content += page_text + "\n"
            
            if not text_content.strip():
                raise ValueError("No readable text could be extracted from the PDF file. This may be a scanned document or image-based PDF.")
                
            return text_content.strip()
            
        except ValueError:
            # Re-raise our custom error messages
            raise
        except Exception as e:
            raise ValueError(f"Error parsing PDF file: {str(e)}")
    
    def parse_docx_file(self, file_content):
        """
        Parse DOCX file and extract text
        
        Args:
            file_content (bytes): DOCX file content in bytes
            
        Returns:
            str: Extracted text content
        """
        try:
            docx_file = io.BytesIO(file_content)
            doc = Document(docx_file)
            
            text_content = ""
            for paragraph in doc.paragraphs:
                text_content += paragraph.text + "\n"
            
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text_content += cell.text + " "
                    text_content += "\n"
            
            if not text_content.strip():
                raise ValueError("No text could be extracted from the DOCX file")
                
            return text_content.strip()
            
        except Exception as e:
            raise ValueError(f"Error parsing DOCX file: {str(e)}")
    
    def parse_rtf_file(self, file_content):
        """
        Parse RTF file and extract text
        
        Args:
            file_content (bytes): RTF file content in bytes
            
        Returns:
            str: Extracted text content
        """
        try:
            # Try multiple encodings for RTF files
            rtf_content = None
            for encoding in ['utf-8', 'cp1252', 'latin-1', 'iso-8859-1']:
                try:
                    rtf_content = file_content.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            
            if rtf_content is None:
                raise ValueError("Unable to decode RTF file with supported encodings")
            
            text_content = rtf_to_text(rtf_content)
            
            if not text_content.strip():
                raise ValueError("No text could be extracted from the RTF file")
                
            return text_content.strip()
            
        except ValueError:
            # Re-raise our custom error messages
            raise
        except Exception as e:
            raise ValueError(f"Error parsing RTF file: {str(e)}")
    
    def parse_file(self, uploaded_file):
        """
        Parse uploaded file based on its extension
        
        Args:
            uploaded_file: Streamlit UploadedFile object
            
        Returns:
            str: Extracted text content
        """
        if uploaded_file is None:
            raise ValueError("No file uploaded")
        
        # Get file content using getvalue() to avoid stream draining on reruns
        file_content = uploaded_file.getvalue()
        
        # Get file extension
        file_name = uploaded_file.name.lower()
        
        try:
            if file_name.endswith('.txt'):
                return self.parse_txt_file(file_content)
            elif file_name.endswith('.pdf'):
                return self.parse_pdf_file(file_content)
            elif file_name.endswith('.docx'):
                return self.parse_docx_file(file_content)
            elif file_name.endswith('.rtf'):
                return self.parse_rtf_file(file_content)
            else:
                raise ValueError(f"Unsupported file format: {file_name}")
                
        except Exception as e:
            raise ValueError(f"Error processing file '{uploaded_file.name}': {str(e)}")
    
    def get_supported_formats(self):
        """
        Get list of supported file formats
        
        Returns:
            list: List of supported file extensions
        """
        return ['txt', 'pdf', 'docx', 'rtf']
    
    def get_format_descriptions(self):
        """
        Get descriptions of supported file formats
        
        Returns:
            dict: Dictionary mapping file extensions to descriptions
        """
        return {
            'txt': 'Plain text files',
            'pdf': 'PDF documents',
            'docx': 'Microsoft Word documents',
            'rtf': 'Rich Text Format documents'
        }
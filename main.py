import praw
from dotenv import load_dotenv
import os
import pandas as pd
from time import sleep
import random
from datetime import datetime
import logging
from utils import preprocessText, sentimentAnalysis
import glob
from visual import show_cloud

# Load environment variables from .env file
load_dotenv()

# Set up basic logging configuration
logging.basicConfig(filename='scrapper.log', level=logging.INFO, format='%(asctime)s - %(message)s')

# Get credentials from environment variables
client_id = os.getenv('CLIENT_ID')
client_secret = os.getenv('CLIENT_SECRET')
user_agent = os.getenv('USER_AGENT')

# Create an output directory
output_dir='output'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Authenticate using PRAW
reddit = praw.Reddit(
    client_id=client_id,
    client_secret=client_secret,
    user_agent=user_agent
)

# Test the connection
try:
    if reddit.read_only:
        logging.info("Connection established successfully.")
except Exception as connectivity_error:
    logging.error(f"Error: {connectivity_error}")
    raise

# print("Rate limit:", reddit.auth.limits)

# Function to retry fetching posts
def retry_fetch_posts(subreddit_name, limit, retries=3, post_type="top"):
    for attempt in range(retries):
        try:
            posts = fetch_posts(subreddit_name, limit, post_type)
            if posts:
                logging.info(f"Successfully fetched posts from r/{subreddit_name} in attempt {attempt+1}/{retries}")
                return posts
            logging.warning(f"No posts fetched in attempt {attempt+1}/{retries}. Retrying...")
        except praw.exceptions.ClientException as client_error:
            logging.error(f"Client error occurred: {client_error}")
            raise
        except praw.exceptions.APIException as api_error:
            logging.error(f"API error occurred: {api_error}")
            raise
        except praw.exceptions.PRAWException as praw_error:
            logging.error(f"General PRAW exception occurred: {praw_error}")
            raise
        except ConnectionError:
            wait_time = random.uniform(5, 15)
            logging.warning(f"Connection error. Retrying in {wait_time:.2f} seconds... (Attempt {attempt+1}/{retries})")
            sleep(wait_time)
        except Exception as e:
            logging.error(f"An unexpected error occurred: {e}")

        logging.error(f"Failed to fetch posts from r/{subreddit_name} after {retries} retries.")
        return []

# Function to fetch posts from a subreddit
def fetch_posts(subreddit_name, limit=None, post_type="top"):
    subreddit = reddit.subreddit(subreddit_name)
    if post_type == "new":
        posts_data = subreddit.new(limit=limit)
    elif post_type == "hot":
        posts_data = subreddit.hot(limit=limit)
    else:
        posts_data = subreddit.top(limit=limit)
    posts = set()

    for post in posts_data:
        # print(post.title)
        # print(post.id)
        # print(post.author)
        # print(post.created_utc)
        # print(post.score)
        # print(post.upvote_ratio)
        # print(post.url)
        # break
        posts.add((post.id, post.author, post.title, post.selftext, post.score, post.num_comments, post.created_utc))
    logging.info(f'Fetched {len(posts)} posts from r/{subreddit_name}')
    return posts

# Read subreddits from the text file
with open('queries.txt', 'r') as file:
    subreddits = file.read().splitlines()

subreddits = [subreddit.strip() for subreddit in subreddits if subreddit.strip()]

# Function to scrape posts from subreddits
def scraper():
    try:
        try:
            count = int(input("Enter the number of posts to fetch per subreddit: "))
        except ValueError:
            count = None
        post_type = input("Enter the post type (top, new, hot): ").strip().lower() or "top"

        if post_type not in ["top", "new", "hot"]:
            logging.error("Invalid post type entered. Please enter 'top', 'new', or 'hot'.")
            return

        logging.info(f"Fetching {count or 'Maximum'} posts of type '{post_type}' per subreddit")
        for subreddit in subreddits:
            if not subreddit: continue

            try:
                # Fetch posts for the current subreddit
                logging.info(f"Fetching posts from r/{subreddit}...")
                posts = retry_fetch_posts(subreddit, count, post_type=post_type)

                if not posts:
                    logging.warning(f"No posts found for r/{subreddit}. Skipping.")
                    continue

                df = pd.DataFrame(posts, columns=["Id", "Author", "Title", "Text", "Score", "Num_Comments", "Timestamp"])
                df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='s')

                logging.info('Preprocessing text and analyzing sentiment...')
                df['Processed_Title'] = df['Title'].apply(preprocessText)
                df['Processed_Text'] = df['Text'].apply(preprocessText)
                df[['Sentiment_Title_Score', 'Sentiment_Title_Label']] = df['Processed_Title'].apply(lambda x: pd.Series(sentimentAnalysis(x)))
                df[['Sentiment_Text_Score', 'Sentiment_Text_Label']] = df['Processed_Text'].apply(lambda x: pd.Series(sentimentAnalysis(x)))

                timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
                file_name = f'{subreddit}_[{post_type}]_{timestamp}.csv'
                file_path = os.path.join(output_dir, file_name)

                df.to_csv(path_or_buf=file_path, header=True, encoding='utf-8', index=False)
                logging.info(f'Fetched posts saved to {file_path}')
                sleep(2)

            except Exception as fetch_post_error:
                logging.error(f"An error occurred while fetching posts from r/{subreddit}: {fetch_post_error}")
                continue

    except Exception as e:
        logging.error(f"Error in scraper execution: {e}")

# Function to combine CSV files
def combine_csv_files():
    try:
        # Get a list of all CSV files in the output directory
        csv_files = glob.glob(os.path.join(output_dir, "*.csv"))

        if not csv_files:
            logging.warning("No CSV files found in the output directory.")
            return

        combined_df = pd.DataFrame()

        for file in csv_files:
            df = pd.read_csv(file)
            combined_df = pd.concat([combined_df, df], ignore_index=True)

        # Remove duplicate rows based on the 'Id' column
        combined_df.drop_duplicates(subset="Id", keep="first", inplace=True)
        combined_df.to_csv('final_output_processed.csv', index=False, encoding='utf-8')
        logging.info(f"Combined CSV saved to 'final_output_processed.csv'")

    except Exception as csv_error:
        logging.error(f"Error while combining CSV files: {csv_error}")

# Main Function
def main():
    try:
        # logging.info("Starting the scrapper...")
        # scraper()
        # logging.info("Scrapper exited successfully.")
        # logging.info("Combining CSV files...")
        # combine_csv_files()
        # logging.info("Process completed successfully.")
        logging.info("Generating WordCloud...")
        show_cloud()
        logging.info("WordCloud generated successfully.")
    except Exception as e:
        logging.error(f"An error occurred in the main function: {e}")
    return 0

if __name__ == "__main__":
    main()
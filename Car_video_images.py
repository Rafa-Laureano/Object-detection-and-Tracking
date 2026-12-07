from convert_video_images import PROJECT, extract_frames

if __name__ == "__main__":
    extract_frames(PROJECT / "curso" / "car_dataset" / "traffic_video_.mp4",
                   PROJECT / "video_frames_cars")

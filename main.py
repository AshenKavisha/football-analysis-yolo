import cv2
from utils import read_video, save_video
from trackers import Tracker
from team_assigner import TeamAssigner

PHASE = "phase6_team_assigner"   # change this name each phase

def main():
    # Read the video frames
    video_frames = read_video('input_videos/08fd33_4.mp4')

    # Initialize the tracker
    tracker = Tracker('models/best.pt')

    tracks = tracker.get_object_tracks(video_frames, read_from_stub=True, stub_path='stubs/tracks_stub_phase5.pkl')

    #assign player teams
    team_assigner = TeamAssigner()

        #assign player teams
    team_assigner = TeamAssigner()

    for frame_num, player_track in enumerate(tracks['players']):
        if len(player_track) >= 2:
            team_assigner.assign_team_color(video_frames[frame_num], player_track)
            break

    for frame_num,player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num],
                                                 track['bbox'],
                                                 player_id)
            tracks['players'][frame_num][player_id]['team']=team
            tracks['players'][frame_num][player_id]['team_color']= team_assigner.team_colors[team]




    # Draw the tracks on the video frames
    output_video_frames = tracker.draw_annotations(video_frames, tracks)


    # Save the video
    save_video(output_video_frames, f'output_videos/output_video_{PHASE}.avi')


if __name__ == "__main__":
    main()

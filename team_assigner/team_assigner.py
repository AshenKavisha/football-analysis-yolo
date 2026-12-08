from sklearn.cluster import KMeans
import numpy as np

class TeamAssigner:
   def __init__(self):
      self.team_colors = {}
      self.player_team_dict = {}

   def get_clustering_model(self,image):
      # Reshape the image to a 2D array of pixels
      image_2d = image.reshape(-1, 3)

      # Apply KMeans clustering to find the dominant colors
      kmeans = KMeans(n_clusters=2, init='k-means++', n_init=10, random_state=0)
      kmeans.fit(image_2d)

      return kmeans



   def get_player_color(self,frame,bbox):
      image = frame[int(bbox[1]):int(bbox[3]),int(bbox[0]):int(bbox[2])]

      h,w = image.shape[:2]

      top_half_image = image[
         int(h * 0.15):int(h * 0.50),
         int(w * 0.20):int(w * 0.80)
      ]


      #get Clustering model

      kmeans = self.get_clustering_model(top_half_image)

      # Get the Cluster labels forr each pixel
      labels = kmeans.labels_

      #reshape the labels to match the original image shape

      clustered_image = labels.reshape(top_half_image.shape[0],top_half_image.shape[1])

      #get the player cluster
      corner_clusters = [clustered_image[0,0],clustered_image[0,-1],clustered_image[-1,0],clustered_image[-1,-1]]
      non_player_cluster = max(set(corner_clusters),key=corner_clusters.count)
      player_cluster = 1 - non_player_cluster

      player_color = kmeans.cluster_centers_[player_cluster]

      return player_color


   def assign_team_color(self,frame,player_detections):
      player_colors = []
      for  _,player_detections in player_detections.items():
         bbox = player_detections['bbox']
         player_color = self.get_player_color(frame,bbox)
         player_colors.append(player_color)

      kmeans = KMeans(n_clusters=2, init='k-means++', n_init=10, random_state=0)
      kmeans.fit(np.array(player_colors))

      self.kmeans = kmeans

      self.team_colors[1] = kmeans.cluster_centers_[0]
      self.team_colors[2] = kmeans.cluster_centers_[1]


   def get_player_team(self, frame, player_bbox, player_id):

    if player_id in self.player_team_dict:
         return self.player_team_dict[player_id]

    player_color = self.get_player_color(frame, player_bbox)

    team_id = self.kmeans.predict(player_color.reshape(1, -1))[0]
    team_id += 1

    if player_id == 22:
       team_id = 1

    self.player_team_dict[player_id] = team_id

    return team_id